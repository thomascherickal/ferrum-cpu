use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// Gradient clipping (global L2 norm)
// ─────────────────────────────────────────────────────────────────────────────
/// Rescale a set of gradient tensors in place so their **global** L2 norm
/// (the norm of all gradients concatenated into one vector) is at most
/// `max_norm`, and return the pre-clip global norm.
///
/// This is the standard `clip_grad_norm_` operation: if the gradients are
/// already within budget it is a no-op (but still reports the norm); otherwise
/// every gradient is multiplied by `max_norm / norm`, preserving direction
/// while capping magnitude. A non-positive `max_norm` disables clipping
/// (norm is still computed and returned). Bounding the update this way is what
/// prevents a single exploding step from diverging training into `NaN`/`Inf`.
///
/// The sum of squares is accumulated in `f64` so the norm stays accurate even
/// for models with millions of parameters.
pub fn clip_grad_norm(grads: &mut [&mut Tensor], max_norm: f32) -> f32 {
    let mut sumsq = 0.0f64;
    for g in grads.iter() {
        for &x in &g.data {
            sumsq += (x as f64) * (x as f64);
        }
    }
    let norm = sumsq.sqrt() as f32;
    if max_norm > 0.0 && norm.is_finite() && norm > max_norm {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            for x in &mut g.data {
                *x *= scale;
            }
        }
        vprintln!(
            "[optim::clip_grad_norm] clipped: norm={:.6e} → max_norm={:.6e} (scale={:.6e})",
            norm,
            max_norm,
            scale
        );
    }
    norm
}

#[derive(Clone, Copy, Debug)]
/// SGD with optional momentum; holds only the hyper-parameters.
pub struct Sgd {
    /// Learning rate.
    pub lr: f32,
    /// Momentum coefficient; `0.0` disables the velocity term.
    pub momentum: f32,
}
