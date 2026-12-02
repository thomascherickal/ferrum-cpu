use super::*;

/// The shared validation with clear messages, before any work: returns the saved precision
/// and the stop condition (a step of [`train_inner`]).
pub(super) fn validate_train(
    p: &TrainParams,
    job: &JobGuard,
) -> Result<(Option<ferrum_core::QKind>, ferrum_core::StopCondition), String> {
    checked_path("output model path", &p.model_path, false)?;
    // Checked before training so a typo costs nothing (`parse_quant` also takes q4/q8/none).
    let quant = parse_quant(&p.quant)?;
    checked_path("corpus path", &p.corpus_path, true)?;
    for (label, v) in [
        ("tokenizer path", &p.tokenizer_path),
        ("checkpoint path", &p.checkpoint_path),
    ] {
        if !v.trim().is_empty() {
            checked_path(label, v, false)?;
        }
    }
    let stop = stop_condition(job.stop(), p.max_seconds)?;
    check_metrics_csv(p)?;
    if p.context_len == 0 {
        return Err("context length must be ≥ 1".into());
    }
    if p.epochs == 0 && p.max_tokens == 0 {
        return Err("epochs must be ≥ 1".into());
    }
    if p.batch_size == 0 {
        return Err("batch size must be ≥ 1".into());
    }
    if p.hidden_dim == 0 {
        return Err("hidden width must be ≥ 1".into());
    }
    if !(p.lr.is_finite() && p.lr > 0.0) {
        return Err("learning rate must be a positive number".into());
    }
    Ok((quant, stop))
}

/// A token file and the tokenizer it was made with.
pub(super) type TokenInput = (ferrum_core::TokenFile, ferrum_core::ByteBpeTokenizer);

/// The corpus: a token file, a large BPE text file streamed from disk, or the text read here
/// (a step of [`train_inner`]).
pub(super) fn load_corpus(p: &TrainParams) -> Result<(Option<TokenInput>, bool, String), String> {
    // A GGUF corpus is a token file (`tokenize`), detected by content like the CLI does: it is
    // streamed from disk instead of read here. Large BPE text files (>= 8 MiB) are also streamed
    // from disk through a temporary TokenFile so training never needs the full corpus in RAM.
    let token_input = if ferrum_core::is_gguf_file(&p.corpus_path) {
        Some(open_token_corpus(p)?)
    } else {
        None
    };
    let stream_disk = token_input.is_none()
        && p.vocab_size >= 256
        && std::fs::metadata(&p.corpus_path)
            .map(|m| m.is_file() && m.len() >= ferrum_core::STREAM_CORPUS_THRESHOLD)
            .unwrap_or(false);
    let corpus = if token_input.is_some() || stream_disk {
        String::new()
    } else {
        let corpus = crate::infra::fmt_err(
            std::fs::read_to_string(&p.corpus_path),
            &format!("cannot read corpus {}", p.corpus_path),
        )?;
        if corpus.trim().is_empty() {
            return Err(format!("corpus {} is empty", p.corpus_path));
        }
        if let Err(e) = validate_for_training(&corpus, p.context_len) {
            return Err(e.to_string());
        }
        corpus
    };
    Ok((token_input, stream_disk, corpus))
}
