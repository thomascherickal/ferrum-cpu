use super::*;

/// Total elements across all tensors. Saturating: a hostile directory's
/// element counts must not overflow the sum (panic in debug, wrap in release).
pub(super) fn param_count(g: &Gguf) -> u64 {
    g.tensors
        .iter()
        .fold(0u64, |acc, t| acc.saturating_add(t.num_elements() as u64))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufSummary {
    pub path: String,
    pub bytes: u64,
    pub version: u32,
    pub architecture: String,
    pub num_tensors: usize,
    /// Total parameters across all tensors (sum of element counts).
    pub param_count: u64,
    pub model_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub tokenizer: String,
    /// Whether `run_gguf` can execute this file (arch llama/qwen2).
    pub runnable: bool,
    pub note: String,
    pub est_int4_mb: f64,
    pub est_int8_mb: f64,
    pub est_f32_mb: f64,
    pub avail_mb: Option<f64>,
}

/// Inspect a GGUF file without loading its weights (streamed header parse).
#[tauri::command]
pub async fn gguf_info(path: String) -> Result<GgufSummary, CmdError> {
    crate::infra::error::blocking(move || {
        checked_path("GGUF path", &path, true)?;
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let g = crate::infra::fmt_err(Gguf::open(&path), &format!("cannot open {path}"))?;
        let arch = g.architecture().unwrap_or("?").to_string();
        let meta_usize = |k: &str| g.meta(k).and_then(|v| v.as_usize()).unwrap_or(0);
        let dim = meta_usize(&format!("{arch}.embedding_length"));
        let n_layers = meta_usize(&format!("{arch}.block_count"));
        let n_heads = meta_usize(&format!("{arch}.attention.head_count"));
        let n_kv = g
            .meta(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_usize())
            .unwrap_or(n_heads);
        let vocab = g
            .tensor("token_embd.weight")
            .filter(|t| t.dims.len() == 2)
            .map(|t| t.dims[1] as usize)
            .unwrap_or_else(|| meta_usize(&format!("{arch}.vocab_size")));
        let tokenizer = match GgufTokenizer::from_gguf(&g) {
            Ok(t) => format!("{:?} ({} tokens)", t.model(), t.vocab_size()),
            Err(_) => "none in file (use token IDs)".to_string(),
        };
        let runnable = arch == "llama" || arch == "qwen2";
        let note = if !runnable {
            format!("architecture '{arch}' is not runnable (llama / qwen2 only)")
        } else {
            "decode is a few tok/s on CPU; prefer int8 for speed, int4 for memory".to_string()
        };
        let mb = |b: usize| b as f64 / 1e6;
        let param_count = param_count(&g);
        Ok(GgufSummary {
            path: path.clone(),
            bytes,
            version: g.version,
            architecture: arch,
            num_tensors: g.tensors.len(),
            param_count,
            model_dim: dim,
            n_layers,
            n_heads,
            n_kv_heads: n_kv,
            vocab_size: vocab,
            tokenizer,
            runnable,
            note,
            est_int4_mb: mb(gguf_resident_bytes(&g, Some(QKind::Int4))),
            est_int8_mb: mb(gguf_resident_bytes(&g, Some(QKind::Int8))),
            est_f32_mb: mb(gguf_resident_bytes(&g, None)),
            avail_mb: available_memory_bytes().map(mb),
        })
    })
    .await
}
