use super::*;

impl Attention {
    /// Attend a single query row `q` (`[q_dim]`) over `len` cached positions in
    /// `kc`/`vc` (`[len · kv_dim]`), writing the `[q_dim]` context to `out`.
    pub(super) fn attend(&self, q: &[f32], kc: &[f32], vc: &[f32], len: usize, out: &mut [f32]) {
        let hd = self.head_dim;
        let kv_dim = self.kv_dim();
        let group = self.n_heads / self.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut scores = vec![0.0f32; len];
        for h in 0..self.n_heads {
            let kvh = h / group;
            let qh = &q[h * hd..h * hd + hd];
            for (j, s) in scores.iter_mut().enumerate() {
                let kj = &kc[j * kv_dim + kvh * hd..j * kv_dim + kvh * hd + hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * kj[d];
                }
                *s = dot * scale;
            }
            // softmax over the cached prefix (causal: only ≤ current position)
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let oh = &mut out[h * hd..h * hd + hd];
            for d in oh.iter_mut() {
                *d = 0.0;
            }
            for (j, &s) in scores.iter().enumerate() {
                let p = s / sum;
                let vj = &vc[j * kv_dim + kvh * hd..j * kv_dim + kvh * hd + hd];
                for d in 0..hd {
                    oh[d] += p * vj[d];
                }
            }
        }
    }

    /// Incremental attention for one new token at position `pos`, appending its
    /// K/V to `cache`. Returns the `[model_dim]` block output.
    pub fn forward_one(&self, x: &[f32], pos: usize, cache: &mut KvLayer) -> Result<Vec<f32>> {
        let dim_in = self.wq.in_features();
        let xt = Tensor::matrix(1, dim_in, x.to_vec())?;
        let (q, k, v) = self.project(&xt, pos)?;
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);
        let len = cache.k.len() / self.kv_dim();
        let mut ctx = vec![0.0f32; self.q_dim()];
        self.attend(&q, &cache.k, &cache.v, len, &mut ctx);
        Ok(self
            .wo
            .forward(&Tensor::matrix(1, self.q_dim(), ctx)?)?
            .data)
    }

    /// Independent full-sequence causal attention over a `[seq, model_dim]`
    /// input. Used for prefill and as the cross-check for [`Self::forward_one`].
    pub fn forward_full(&self, x: &Tensor) -> Result<Tensor> {
        let (seq, dim_in) = x.matrix_dims()?;
        let kv_dim = self.kv_dim();
        let mut kc = vec![0.0f32; seq * kv_dim];
        let mut vc = vec![0.0f32; seq * kv_dim];
        let mut q_all = vec![0.0f32; seq * self.q_dim()];
        for t in 0..seq {
            let row = Tensor::matrix(1, dim_in, x.data[t * dim_in..(t + 1) * dim_in].to_vec())?;
            let (q, k, v) = self.project(&row, t)?;
            q_all[t * self.q_dim()..(t + 1) * self.q_dim()].copy_from_slice(&q);
            kc[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k);
            vc[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v);
        }
        let mut out = vec![0.0f32; seq * dim_in];
        let mut ctx = vec![0.0f32; self.q_dim()];
        for t in 0..seq {
            // Causal: position t attends to cached positions 0..=t.
            self.attend(
                &q_all[t * self.q_dim()..(t + 1) * self.q_dim()],
                &kc,
                &vc,
                t + 1,
                &mut ctx,
            );
            let o = self
                .wo
                .forward(&Tensor::matrix(1, self.q_dim(), ctx.clone())?)?;
            out[t * dim_in..(t + 1) * dim_in].copy_from_slice(&o.data);
        }
        Tensor::matrix(seq, dim_in, out)
    }
}
