use super::*;

impl Adam {
    /// Standard defaults: β1=0.9, β2=0.999, ε=1e-8, no weight decay.
    pub fn new(lr: f32) -> Self {
        vprintln!("[optim::Adam::new] lr={}", lr);
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }

    /// AdamW with decoupled `weight_decay` (see the struct docs).
    pub fn with_weight_decay(lr: f32, weight_decay: f32) -> Self {
        Self {
            weight_decay,
            ..Self::new(lr)
        }
    }

    /// m ← β1·m + (1−β1)·g;  v ← β2·v + (1−β2)·g²;
    /// param ← param − lr·(m̂/(√v̂ + ε) + weight_decay·param)  with bias-corrected
    /// m̂, v̂ (the weight-decay term is the decoupled AdamW addition).
    pub fn step(
        &self,
        t: u64,
        param: &mut Tensor,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
    ) -> Result<()> {
        if param.shape != grad.shape || param.shape != m.shape || param.shape != v.shape {
            return Err(InferError::DimMismatch(format!(
                "adam step: param {:?}, grad {:?}, m {:?}, v {:?} shapes differ",
                param.shape, grad.shape, m.shape, v.shape
            )));
        }
        if t == 0 {
            return Err(InferError::DimMismatch("adam timestep must be ≥ 1".into()));
        }
        let bc1 = 1.0 - self.beta1.powi(t.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - self.beta2.powi(t.min(i32::MAX as u64) as i32);
        for i in 0..param.data.len() {
            let g = grad.data[i];
            m.data[i] = self.beta1 * m.data[i] + (1.0 - self.beta1) * g;
            v.data[i] = self.beta2 * v.data[i] + (1.0 - self.beta2) * g * g;
            let m_hat = m.data[i] / bc1;
            let v_hat = v.data[i] / bc2;
            // Keep the plain-Adam term in its original form so a zero
            // weight_decay is bit-identical to pre-AdamW; only add the decoupled
            // decay when it is non-zero.
            let mut update = self.lr * m_hat / (v_hat.sqrt() + self.eps);
            if self.weight_decay != 0.0 {
                update += self.lr * self.weight_decay * param.data[i];
            }
            param.data[i] -= update;
        }
        if verbose::is_verbose() {
            verbose::check_nan_inf(&param.data, "Adam::step param");
        }
        Ok(())
    }
}
