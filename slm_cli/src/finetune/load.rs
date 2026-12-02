use super::*;
use ferrum_core::{Gguf, GgufTokenizer, LlamaModel};

/// Open + f32-load the base model (training needs full-precision masters), after the memory
/// guard. Returns the resident estimate, the tokenizer and the model.
pub(super) fn open_model(
    args: &Args,
    gguf_path: &str,
) -> Result<(usize, GgufTokenizer, LlamaModel), Box<dyn std::error::Error>> {
    println!("Opening {gguf_path} (streamed)…");
    let g = crate::util::fmt_err(
        Gguf::open(gguf_path),
        &format!("cannot open GGUF {gguf_path}"),
    )?;
    println!(
        "  GGUF v{}   architecture = {}",
        g.version,
        g.architecture().unwrap_or("?")
    );
    let est = estimate_resident_bytes(&g, None); // f32
    println!("  estimated resident (f32) ≈ {:.2} GB", est as f64 / 1e9);
    if let Some(e) = available_memory_bytes().and_then(|avail| {
        println!("  available memory         ≈ {:.2} GB", avail as f64 / 1e9);
        let train_est = finetune_peak_bytes(est);
        println!(
            "  estimated training RAM   ≈ {:.2} GB (weights + grad + Adam m/v + checkpoint save)",
            train_est as f64 / 1e9
        );
        finetune_memory_error(train_est, avail, args.has("force"))
    }) {
        return Err(e.into());
    }

    let tok = GgufTokenizer::from_gguf(&g)
        .map_err(|_| "this GGUF has no tokenizer; text fine-tuning needs one")?;
    println!(
        "  tokenizer = {:?}  (vocab {})",
        tok.model(),
        tok.vocab_size()
    );

    println!("Loading weights (f32)…");
    let t0 = Instant::now();
    let model = crate::util::fmt_err(g.load_llama_prec(None), "cannot load model")?;
    println!(
        "  loaded in {:.2}s: {} layers, dim {}, vocab {}, ctx {}",
        t0.elapsed().as_secs_f32(),
        model.cfg.n_layers,
        model.cfg.model_dim,
        model.cfg.vocab_size,
        model.cfg.context_len,
    );
    Ok((est, tok, model))
}

/// Read + tokenize the corpus; also its identity, which the checkpoint records.
pub(super) fn corpus_tokens(
    tok: &GgufTokenizer,
    corpus_path: &str,
) -> Result<(Vec<usize>, String), Box<dyn std::error::Error>> {
    let text = crate::util::fmt_err(
        std::fs::read_to_string(corpus_path),
        &format!("cannot read corpus {corpus_path}"),
    )?;
    let mut tokens: Vec<usize> = Vec::new();
    if let Some(bos) = tok.prefix_bos() {
        tokens.push(bos);
    }
    tokens.extend(tok.encode(&text));
    // The corpus identity the checkpoint records and a resume checks.
    let corpus_id = crate::util::fmt_err(
        slm_cli::hash::file_id(corpus_path),
        &format!("cannot read corpus {corpus_path}"),
    )?;
    println!("  corpus: {} chars → {} tokens", text.len(), tokens.len());
    Ok((tokens, corpus_id))
}
