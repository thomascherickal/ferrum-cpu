use super::*;

/// Open the Train tab's corpus as a token file with its tokenizer (the CLI's checks: the tokenizer
/// is the one the file was made with, and the vocabulary is BPE).
pub(super) fn open_token_corpus(
    p: &TrainParams,
) -> Result<(ferrum_core::TokenFile, ferrum_core::ByteBpeTokenizer), String> {
    let tok = p.tokenizer_path.trim();
    slm_cli::token_corpus::open_token_file(
        &p.corpus_path,
        Some(tok).filter(|t| !t.is_empty()),
        p.vocab_size == 0,
    )
    .map_err(|e| {
        e.replace(
            "training from a token file needs --tokenizer <tok.gguf>, the file `tokenize` used",
            "training from a token file needs the Tokenizer file field: the file Tokenize corpus used",
        )
        .replace("--vocab 0 (character-level)", "Vocab 0 (character-level)")
        .replace("re-run `tokenize` with it", "run Tokenize corpus again with it")
    })
}

/// `sha256:<hex>` of the corpus file when the run writes a checkpoint (the CLI's rule), else none.
pub(super) fn corpus_id(p: &TrainParams) -> Result<Option<String>, String> {
    if p.checkpoint_path.trim().is_empty() {
        return Ok(None);
    }
    slm_cli::hash::file_id(&p.corpus_path)
        .map(Some)
        .map_err(|e| format!("cannot read corpus {}: {e}", p.corpus_path))
}

/// The result of a finished (or stopped) run whose model `slm` was saved.
pub(super) fn train_result(
    p: &TrainParams,
    slm: &GenerativeSLM,
    seconds: f64,
    last_loss: &std::sync::atomic::AtomicU32,
    job: &JobGuard,
) -> TrainResult {
    let bytes = std::fs::metadata(&p.model_path)
        .map(|m| m.len())
        .unwrap_or(0);
    let stopped = job.stop().stopped();
    let tokenizer = if slm.meta.tokenizer_state.is_empty() {
        "character-level".to_string()
    } else {
        "byte-level BPE".to_string()
    };
    TrainResult {
        model_path: p.model_path.clone(),
        method: p.method.clone(),
        seconds,
        final_loss: f32::from_bits(last_loss.load(std::sync::atomic::Ordering::Relaxed)),
        input_dim: slm.meta.input_dim,
        output_dim: slm.meta.output_dim,
        tokenizer,
        layers: slm.model.len(),
        bytes,
        stopped: stopped.is_some(),
        stopped_at_step: stopped.map(|(_, step)| step),
    }
}
