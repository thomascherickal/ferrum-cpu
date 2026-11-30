use super::*;

impl Sgd {
    /// Plain SGD (momentum `0.0`) with learning rate `lr`.
    pub fn new(lr: f32) -> Self {
        vprintln!("[optim::Sgd::new] lr={}", lr);
        Self { lr, momentum: 0.0 }
    }
    /// SGD with learning rate `lr` and momentum coefficient `m`.
    pub fn with_momentum(lr: f32, m: f32) -> Self {
        vprintln!("[optim::Sgd::with_momentum] lr={}, momentum={}", lr, m);
        Self { lr, momentum: m }
    }

    /// v ← momentum·v + grad;  param ← param − lr·v
    pub fn step(&self, param: &mut Tensor, grad: &Tensor, vel: &mut Tensor) -> Result<()> {
        if param.shape != grad.shape || param.shape != vel.shape {
            return Err(InferError::DimMismatch(format!(
                "step: param {:?}, grad {:?}, vel {:?} shapes differ",
                param.shape, grad.shape, vel.shape
            )));
        }
        if verbose::is_verbose() {
            let (gmin, gmax, gmean) = verbose::stats(&grad.data);
            vprintln!("[optim::Sgd::step] shape={:?}, lr={}, momentum={}, grad stats: min={:.6e}, max={:.6e}, mean={:.6e}",
                param.shape, self.lr, self.momentum, gmin, gmax, gmean);
        }

        let mut max_update = 0.0f32;
        for i in 0..param.data.len() {
            vel.data[i] = self.momentum * vel.data[i] + grad.data[i];
            let update = self.lr * vel.data[i];
            if update.abs() > max_update {
                max_update = update.abs();
            }
            param.data[i] -= update;
        }

        if verbose::is_verbose() {
            vprintln!("[optim::Sgd::step]   max |update|={:.6e}", max_update);
            let (pmin, pmax, pmean) = verbose::stats(&param.data);
            vprintln!(
                "[optim::Sgd::step]   post-step param: min={:.6e}, max={:.6e}, mean={:.6e}",
                pmin,
                pmax,
                pmean
            );
            verbose::check_nan_inf(&param.data, "Sgd::step param");
            verbose::check_nan_inf(&vel.data, "Sgd::step velocity");
        }
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Learning-rate schedule (warmup + decay)
// ─────────────────────────────────────────────────────────────────────────────
/// Post-warmup decay shape for [`LrSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LrDecay {
    /// Smooth half-cosine from `base_lr` down to `min_lr`.
    Cosine,
    /// Straight line from `base_lr` down to `min_lr`.
    Linear,
}

/// Learning-rate schedule: a linear warmup from 0 up to `base_lr` over the
/// first `warmup_steps`, then a `decay` (cosine or linear) down to `min_lr` by
/// `total_steps`. This is the standard transformer recipe — warmup keeps the
/// early, high-variance Adam steps from destabilising the model, and decay lets
/// it settle near a minimum. A fixed learning rate (the previous behaviour)
/// makes larger models fragile and slower to converge.
///
/// Steps are 1-based (matching the optimizer's timestep `t`): `lr_at(1)` is the
/// first step. `lr_at` is a pure function of the step, so it is reproducible and
/// independent of how the optimizer is driven.
#[derive(Clone, Copy, Debug)]
pub struct LrSchedule {
    /// Peak learning rate, reached at the end of warmup.
    pub base_lr: f32,
    /// Learning rate the decay settles at.
    pub min_lr: f32,
    /// Number of linear-warmup steps.
    pub warmup_steps: u64,
    /// Step at which decay reaches `min_lr`.
    pub total_steps: u64,
    /// Decay shape after warmup.
    pub decay: LrDecay,
}
