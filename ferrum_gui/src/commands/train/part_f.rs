use super::*;

/// The transformer's shape checks and its [`TransformerConfig`] and [`ValidationConfig`]
/// (a step of [`train_inner`]); a refusal turns the engine's verbose mode off again.
pub(super) fn transformer_config(
    p: &TrainParams,
    stop: ferrum_core::StopCondition,
    corpus_id: Option<String>,
) -> Result<(TransformerConfig, ValidationConfig), String> {
    if p.num_heads == 0 || !p.embed_dim.is_multiple_of(p.num_heads) {
        ferrum_core::set_verbose(false);
        return Err(format!(
            "embedding dim ({}) must be divisible by heads ({})",
            p.embed_dim, p.num_heads
        ));
    }
    if p.num_blocks == 0 {
        ferrum_core::set_verbose(false);
        return Err("transformer blocks must be ≥ 1".into());
    }
    if p.vocab_size != 0 && p.vocab_size < 256 {
        ferrum_core::set_verbose(false);
        return Err("vocab must be 0 (character-level) or ≥ 256 (byte-level BPE)".into());
    }
    // Backward compatibility (CLAUDE.md): new TransformerConfig fields default via
    // `..default()` even while every current field is listed.
    #[allow(clippy::needless_update)]
    let cfg = TransformerConfig {
        context_len: p.context_len,
        embed_dim: p.embed_dim,
        num_heads: p.num_heads,
        num_blocks: p.num_blocks,
        hidden_dim: p.hidden_dim,
        epochs: p.epochs,
        lr: p.lr,
        batch_size: p.batch_size,
        vocab_size: p.vocab_size,
        weight_decay: p.weight_decay,
        dropout: p.dropout,
        window_stride: p.window_stride,
        max_tokens: p.max_tokens,
        qat: p.qat,
        grad_clip: p.grad_clip,
        cosine_lr: p.cosine_lr,
        warmup_steps: p.warmup_steps,
        weight_tying: p.weight_tying,
        tokenizer_path: p.tokenizer_path.trim().to_string(),
        checkpoint_path: p.checkpoint_path.trim().to_string(),
        checkpoint_every: p.checkpoint_every,
        resume: p.resume,
        log_every_steps: 0,
        stop,
        metrics_csv: p.metrics_csv.trim().to_string(),
        skip_memory_check: p.force,
        // The same identity the CLI records, so a checkpoint resumes from either.
        corpus_id,
        ..TransformerConfig::default()
    };
    let val = ValidationConfig {
        val_fraction: p.val_fraction,
        patience: p.patience,
    };
    Ok((cfg, val))
}
