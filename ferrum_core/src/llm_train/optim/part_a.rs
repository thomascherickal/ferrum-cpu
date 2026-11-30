use super::*;

impl LlamaTrainer {
    pub(in super::super) fn snapshot_weights(&self) -> Vec<Vec<f32>> {
        param_data_ref(&self.model)
            .iter()
            .map(|s| s.to_vec())
            .collect()
    }

    pub(in super::super) fn restore_weights(&mut self, snap: &[Vec<f32>]) {
        for (s, src) in param_data_mut(&mut self.model).into_iter().zip(snap) {
            s.copy_from_slice(src);
        }
        self.model.sync_tied_head();
    }

    /// Snap every weight **matrix** onto the int8 grid in place, per output-row.
    /// The GGUF writers use Q8_0 (32-element blocks, f16 scale); per-row scales
    /// are a close QAT-noise approximation of that grid, not an exact match.
    pub(in super::super) fn fake_quantize_weights(&mut self) {
        let meta = param_meta(&self.model);
        for (s, (rows, is_matrix)) in param_data_mut(&mut self.model).into_iter().zip(meta) {
            if is_matrix {
                crate::quant::fake_quantize_int8_per_channel(s, rows.max(1));
            }
        }
        self.model.sync_tied_head();
    }

    /// Rescale `self.grads` so their global L2 norm is at most `max_norm`,
    /// returning the pre-clip norm.
    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let mut sumsq = 0.0f64;
        for s in self.grads.slices() {
            for &x in s {
                sumsq += (x as f64) * (x as f64);
            }
        }
        let norm = sumsq.sqrt() as f32;
        if max_norm > 0.0 && norm.is_finite() && norm > max_norm {
            let scale = max_norm / norm;
            for s in self.grads.slices_mut() {
                for x in s.iter_mut() {
                    *x *= scale;
                }
            }
        }
        norm
    }

    pub(super) fn optimizer_step(&mut self) {
        self.step_t += 1;
        let t = self.step_t;
        let lr = match self.lr_schedule {
            Some(s) => s.lr_at(t),
            None => self.adam.lr,
        };
        let (b1, b2, eps, wd) = (
            self.adam.beta1,
            self.adam.beta2,
            self.adam.eps,
            self.weight_decay,
        );
        let bc1 = 1.0 - b1.powi(t.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - b2.powi(t.min(i32::MAX as u64) as i32);

        let meta = param_meta(&self.model);
        let mut params = param_data_mut(&mut self.model);
        let grads = self.grads.slices();
        let mut ms = self.m.slices_mut();
        let mut vs = self.v.slices_mut();

        for idx in 0..params.len() {
            let (_, is_matrix) = meta[idx];
            let p = &mut params[idx];
            let g = grads[idx];
            let mb = &mut ms[idx];
            let vb = &mut vs[idx];
            for i in 0..p.len() {
                let gi = g[i];
                mb[i] = b1 * mb[i] + (1.0 - b1) * gi;
                vb[i] = b2 * vb[i] + (1.0 - b2) * gi * gi;
                let m_hat = mb[i] / bc1;
                let v_hat = vb[i] / bc2;
                let mut update = lr * m_hat / (v_hat.sqrt() + eps);
                if wd != 0.0 && is_matrix {
                    update += lr * wd * p[i];
                }
                p[i] -= update;
            }
        }
        self.model.sync_tied_head();
    }
}
