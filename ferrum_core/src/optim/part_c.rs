use super::*;

impl LrSchedule {
    /// Warmup-then-cosine-decay to zero — the most common transformer schedule.
    pub fn warmup_cosine(base_lr: f32, warmup_steps: u64, total_steps: u64) -> Self {
        Self {
            base_lr,
            min_lr: 0.0,
            warmup_steps,
            total_steps,
            decay: LrDecay::Cosine,
        }
    }

    /// Warmup-then-linear-decay to zero.
    pub fn warmup_linear(base_lr: f32, warmup_steps: u64, total_steps: u64) -> Self {
        Self {
            base_lr,
            min_lr: 0.0,
            warmup_steps,
            total_steps,
            decay: LrDecay::Linear,
        }
    }

    /// Learning rate at 1-based `step`. Ramps 0 → `base_lr` across the warmup,
    /// peaks at `base_lr` exactly at `warmup_steps`, decays to `min_lr` by
    /// `total_steps`, and stays at `min_lr` thereafter.
    pub fn lr_at(&self, step: u64) -> f32 {
        let step = step.max(1);
        if step <= self.warmup_steps {
            // Linear warmup; reaches base_lr exactly at warmup_steps.
            return self.base_lr * (step as f32 / self.warmup_steps.max(1) as f32);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = (step - self.warmup_steps) as f32 / decay_steps as f32; // (0, 1)
        let factor = match self.decay {
            LrDecay::Linear => 1.0 - progress,
            LrDecay::Cosine => 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()),
        };
        self.min_lr + (self.base_lr - self.min_lr) * factor
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Adam
// ─────────────────────────────────────────────────────────────────────────────
/// Adam optimizer (Kingma & Ba, 2015) with bias correction, plus optional
/// **decoupled weight decay** (AdamW; Loshchilov & Hutter, 2019). Stateless like
/// `Sgd` — each parameter owns its first/second moment buffers and passes the
/// shared 1-based timestep `t` to every `step` call.
///
/// `weight_decay == 0.0` (the default) is plain Adam, bit-identical to before.
/// A positive value pulls each weight toward zero by `lr · weight_decay · w`
/// *in addition to* the Adam step — decoupled from the gradient/`v̂` scaling,
/// which is what distinguishes AdamW from naive L2 regularization.
#[derive(Clone, Copy, Debug)]
pub struct Adam {
    /// Learning rate.
    pub lr: f32,
    /// Decay rate of the first-moment estimate.
    pub beta1: f32,
    /// Decay rate of the second-moment estimate.
    pub beta2: f32,
    /// Small constant added to the denominator for numerical stability.
    pub eps: f32,
    /// Decoupled (AdamW) weight-decay coefficient; `0.0` is plain Adam.
    pub weight_decay: f32,
}
