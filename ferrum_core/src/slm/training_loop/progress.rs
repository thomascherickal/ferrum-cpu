//! The progress line, the step token count and the atomic checkpoint write.
use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::slm::metrics_log::format_eta;
use crate::train_transformer::TransformerNet;

/// The throttled progress line printed every `log_every_steps` steps. The ETA assumes the
/// steps so far are typical of the remaining ones.
pub(super) fn progress_line(
    step: u64,
    total_steps: u64,
    steps_done: u64,
    tokens_done: f64,
    secs: f64,
    grad_norm: Option<f32>,
) -> String {
    let rate = tokens_done / secs.max(1e-9);
    let eta = secs / steps_done.max(1) as f64 * total_steps.saturating_sub(step) as f64;
    let norm = grad_norm.map_or(String::new(), |n| format!("  grad_norm {n:.3}"));
    format!(
        "[train] step {step}/{total_steps}  tokens/s {rate:.0}{norm}  elapsed {secs:.0}s  eta {}",
        format_eta(eta)
    )
}

/// Write a training checkpoint atomically (temp file + rename), so a crash
/// mid-write never leaves a truncated checkpoint behind.
pub(super) fn write_checkpoint(path: &str, net: &TransformerNet, rng: &Rng) -> Result<()> {
    crate::fs_atomic::atomic_write(path, &net.save_checkpoint(rng))
}

/// Tokens one optimizer step consumes (`batch` windows of `t` tokens), or an error when the
/// product does not fit a `usize`.
pub(super) fn tokens_per_step(batch: usize, t: usize) -> Result<usize> {
    batch.checked_mul(t).ok_or_else(|| {
        InferError::DimMismatch(format!(
            "--batch {batch} x --context {t} is too large to train (the product overflows); \
             lower --batch or --context"
        ))
    })
}
