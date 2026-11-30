use super::*;

/// Apply RoPE to one `[n_heads·head_dim]` row; `transpose = true` rotates by −θ
/// (the backward direction, since RoPE is an orthogonal rotation).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn rope_apply(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    base: f32,
    rope_type: RopeType,
    scaling: &RopeScaling,
    transpose: bool,
) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = (base as f64).powf(-2.0 * i as f64 / rope_dim as f64) as f32;
            let theta = scaling.angle(pos, i, freq);
            let (mut s, c) = theta.sin_cos();
            if transpose {
                s = -s;
            }
            let (ia, ib) = match rope_type {
                RopeType::Norm => (off + 2 * i, off + 2 * i + 1),
                RopeType::Neox => (off + i, off + i + half),
            };
            let (a, b) = (x[ia], x[ib]);
            x[ia] = a * c - b * s;
            x[ib] = a * s + b * c;
        }
    }
}

/// Mean next-token cross-entropy and its gradient `dL/d logits` (`[seq, vocab]`).
/// Position `t` predicts `tokens[t+1]`; the last position has no target.
pub(in super::super) fn cross_entropy(
    logits: &[f32],
    tokens: &[usize],
    vocab: usize,
) -> (f32, Vec<f32>) {
    let seq = tokens.len();
    let n_targets = seq.saturating_sub(1).max(1);
    let mut d = vec![0.0f32; seq * vocab];
    let mut loss = 0.0f32;
    for t in 0..seq.saturating_sub(1) {
        let row = &logits[t * vocab..t * vocab + vocab];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        let mut probs = vec![0.0f32; vocab];
        for j in 0..vocab {
            probs[j] = (row[j] - m).exp();
            sum += probs[j];
        }
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let target = tokens[t + 1];
        loss += -crate::loss::clamp_prob(probs[target]).ln();
        for j in 0..vocab {
            d[t * vocab + j] = (probs[j] - if j == target { 1.0 } else { 0.0 }) / n_targets as f32;
        }
    }
    (loss / n_targets as f32, d)
}

/// Aborts with [`InferError::Diverged`] (same wording as `train`) when the loss is NaN or infinite.
pub(in super::super) fn check_loss_finite(loss: f32) -> Result<()> {
    if loss.is_finite() {
        Ok(())
    } else {
        Err(InferError::Diverged(format!(
            "the loss became {loss}; lower --lr or set --clip"
        )))
    }
}
