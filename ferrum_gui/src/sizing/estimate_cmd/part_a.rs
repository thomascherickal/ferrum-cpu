use super::*;

/// Size of an existing regular file the webview named (`None` if unusable).
pub(super) fn file_len(path: &str) -> Option<u64> {
    if path.trim().is_empty() {
        return None;
    }
    checked_path("path", path, true).ok()?;
    std::fs::metadata(path).ok().map(|m| m.len())
}

pub(super) fn open(path: &str) -> Option<(Gguf, u64)> {
    let len = file_len(path)?;
    Some((Gguf::open(path).ok()?, len))
}

pub(super) fn elements(g: &Gguf, name: &str) -> u64 {
    g.tensor(name).map_or(0, |t| t.num_elements() as u64)
}

/// Facts of a Ferrum SLM from its GGUF header (no weights are read).
pub fn slm_facts(path: &str) -> Option<SlmFacts> {
    let (g, file_bytes) = open(path)?;
    let params = g
        .tensors
        .iter()
        .map(|t| t.num_elements() as u64)
        .sum::<u64>();
    let tables = elements(&g, "token_embd.weight") + elements(&g, "position_embd.weight");
    let vocab = g
        .tensor("token_embd.weight")
        .filter(|t| t.dims.len() == 2)
        .map_or(0, |t| t.dims[1] as usize);
    Some(SlmFacts {
        params,
        matmul_params: params.saturating_sub(tables),
        vocab,
        file_bytes,
    })
}

/// Is `path` a Llama/Qwen GGUF (rather than a Ferrum model)?
pub(super) fn is_imported(path: &str) -> bool {
    open(path).is_some_and(|(g, _)| matches!(g.architecture(), Some("llama" | "qwen2")))
}

/// Facts of an imported Llama/Qwen GGUF from its header.
pub fn gguf_facts(path: &str) -> Option<GgufFacts> {
    let (g, file_bytes) = open(path)?;
    let arch = g.architecture().unwrap_or("llama").to_string();
    let meta = |k: &str| {
        g.meta(&format!("{arch}.{k}"))
            .and_then(|v| v.as_usize())
            .unwrap_or(0)
    };
    Some(GgufFacts {
        params: g.tensors.iter().map(|t| t.num_elements() as u64).sum(),
        embed_params: elements(&g, "token_embd.weight"),
        has_output_head: g.tensor("output.weight").is_some(),
        n_layers: meta("block_count"),
        context_len: meta("context_length"),
        file_bytes,
    })
}

/// Bytes of every file the Prepare tab would read (`None` while no input is usable).
/// ponytail: walks the folders on every (debounced) form change; a huge tree makes the tooltip slow.
pub(super) fn input_bytes(p: &JobParams) -> Option<u64> {
    let inputs: Vec<String> = p
        .input_paths
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| checked_input("input", s).is_ok())
        .collect();
    if inputs.is_empty() {
        return None;
    }
    let files =
        slm_cli::prepare::expand_inputs(&inputs, std::path::Path::new(p.out_dir.trim())).ok()?;
    Some(
        files
            .iter()
            .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()))
            .sum(),
    )
}

/// The header facts of a token file, when `path` is one: tokens, documents, vocabulary.
pub(super) fn token_file_facts(path: &str) -> Option<(u64, u64, usize)> {
    if path.trim().is_empty() || checked_path("path", path, true).is_err() {
        return None;
    }
    if !ferrum_core::is_gguf_file(path) {
        return None;
    }
    let f = ferrum_core::TokenFile::open(path).ok()?;
    Some((f.len() as u64, f.documents(), f.vocab_size()))
}
