//! Fused softmax cross-entropy loss and its gradient.
use crate::error::{InferError, Result};
use crate::tensor::Tensor;
use crate::verbose;

/// Clamps a probability away from zero so `ln` stays finite, but lets NaN
/// through: `f32::max(NaN, x)` returns `x`, which would turn a NaN model into a
/// finite loss and hide divergence.
pub(crate) fn clamp_prob(p: f32) -> f32 {
    if p.is_nan() {
        p
    } else {
        p.max(1e-12)
    }
}

/// Returns (mean_loss, dL/d_logits) for a batch.
/// `logits` shape: [batch, num_classes]. `targets`: one class index per row.
#[allow(clippy::needless_range_loop)]
pub fn softmax_cross_entropy(logits: &Tensor, targets: &[usize]) -> Result<(f32, Tensor)> {
    let (batch, vocab) = logits.matrix_dims()?;
    if targets.len() != batch {
        return Err(InferError::DimMismatch(format!(
            "{} targets for batch of {batch}",
            targets.len()
        )));
    }
    vprintln!(
        "[loss::softmax_cross_entropy] batch={}, vocab={}",
        batch,
        vocab
    );

    let mut grad = vec![0.0f32; batch * vocab];
    let mut total_loss = 0.0f32;
    let inv_batch = 1.0 / batch as f32;

    for i in 0..batch {
        let base = i * vocab;
        // Numerically stable softmax.
        let max = logits.data[base..base + vocab]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; vocab];
        let mut sum = 0.0f32;
        for j in 0..vocab {
            let e = (logits.data[base + j] - max).exp();
            probs[j] = e;
            sum += e;
        }
        for j in 0..vocab {
            probs[j] /= sum;
        }

        let t = targets[i];
        if t >= vocab {
            return Err(InferError::DimMismatch(format!(
                "target index {t} ≥ num_classes {vocab}"
            )));
        }
        let sample_loss = -clamp_prob(probs[t]).ln();
        total_loss += sample_loss;

        if verbose::is_verbose() && batch <= 16 {
            vprintln!("[loss::softmax_cross_entropy]   sample[{}]: target={}, prob[t]={:.6}, loss={:.6}, max_logit={:.4}, softmax_sum={:.6}",
                i, t, probs[t], sample_loss, max, sum);
        }

        for j in 0..vocab {
            grad[base + j] = (probs[j] - if j == t { 1.0 } else { 0.0 }) * inv_batch;
        }
    }

    let mean_loss = total_loss * inv_batch;
    vprintln!("[loss::softmax_cross_entropy] mean_loss={:.6}", mean_loss);

    if verbose::is_verbose() {
        if mean_loss.is_nan() {
            crate::verbose::log_line(
                "[ferrum_core::WARN] ⚠️  softmax_cross_entropy returned NaN loss!",
            );
        }
        let (gmin, gmax, gmean) = verbose::stats(&grad);
        vprintln!(
            "[loss::softmax_cross_entropy] gradient stats: min={:.6e}, max={:.6e}, mean={:.6e}",
            gmin,
            gmax,
            gmean
        );
        verbose::check_nan_inf(&grad, "softmax_cross_entropy gradient");
    }

    Ok((mean_loss, Tensor::matrix(batch, vocab, grad)?))
}
