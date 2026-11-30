//! Backward passes: in-place and owned-gradient (worker) variants.
use crate::error::Result;
use crate::tensor::Tensor;
use crate::train_transformer::block::BlockGrads;
use crate::train_transformer::forward::FwdCache;
use crate::train_transformer::kernels::{ln_bwd, matmul_bwd};
use crate::train_transformer::TransformerNet;

mod block;
mod embed;

impl TransformerNet {
    /// Overwrite every gradient tensor from a flat vector in canonical
    /// parameter order (as produced by [`TransformerNet::backward_grads`], e.g.
    /// a summed cross-shard gradient), so a subsequent [`TransformerNet::step`]
    /// applies it. Panics if `flat` has the wrong length.
    pub(crate) fn load_grads(&mut self, flat: &[f32]) {
        let mut offset = 0usize;
        for g in self.grad_tensors_mut() {
            let n = g.data.len();
            g.data.copy_from_slice(&flat[offset..offset + n]);
            offset += n;
        }
        debug_assert_eq!(offset, flat.len(), "load_grads: length mismatch");
    }

    /// Backprop `dlogits` (e.g. from `softmax_cross_entropy`) through the
    /// whole network, storing the result in every parameter's `.grad`.
    ///
    /// (Each training step calls [`TransformerNet::zero_grad`] then a single
    /// `backward`, so storing is equivalent to the previous accumulate.)
    pub fn backward(&mut self, dlogits: &Tensor, cache: &FwdCache) -> Result<()> {
        let flat = self.backward_grads(dlogits, cache)?;
        self.load_grads(&flat);
        Ok(())
    }

    /// Backprop `dlogits` against the (read-only) weights and return the flat
    /// gradient vector in canonical parameter order — the same layout
    /// [`TransformerNet::load_grads`] consumes.
    ///
    /// Takes `&self` and allocates only the gradient buffer (≈4 B/param), so the
    /// data-parallel workers in [`train_transformer_epoch_threaded`] can share
    /// the master weights instead of deep-cloning the whole network
    /// (weights+grad+Adam moments ≈16 B/param per worker). `backward` is the
    /// in-place wrapper that stores the result into the owned parameters.
    pub(crate) fn backward_grads(&self, dlogits: &Tensor, cache: &FwdCache) -> Result<Vec<f32>> {
        let (t, batch) = (self.context_len, cache.batch);

        // LM head + final LayerNorm (each produced exactly once).
        let (g_head_w, d_normf) = matmul_bwd(&cache.norm_f, &self.head_w.data, dlogits)?;
        let (mut dx, g_lnf_g, g_lnf_b) =
            ln_bwd(&d_normf, &cache.xhat_f, &cache.inv_std_f, &self.lnf_g.data)?;

        // Per-block grads, computed in reverse but stored by block index so they
        // can be emitted in forward (canonical) order.
        let mut block_grads: Vec<Option<BlockGrads>> =
            (0..self.blocks.len()).map(|_| None).collect();
        for (bi, (blk, bc)) in self.blocks.iter().zip(&cache.blocks).enumerate().rev() {
            let (d_in, grads) = self.block_bwd(blk, bc, dx, (batch, t))?;
            dx = d_in;
            block_grads[bi] = Some(grads);
        }
        let (g_tok, g_pos) = self.embed_grads(&cache.tokens, &dx);

        // Assemble the flat gradient in canonical parameter order.
        let mut out = Vec::with_capacity(self.flat_len());
        out.extend_from_slice(&g_tok);
        out.extend_from_slice(&g_pos);
        for bg in block_grads {
            let bg = bg.expect("every block's gradient was computed");
            for g in [
                &bg.ln1_g, &bg.ln1_b, &bg.q_w, &bg.q_b, &bg.k_w, &bg.k_b, &bg.v_w, &bg.v_b,
                &bg.o_w, &bg.o_b, &bg.ln2_g, &bg.ln2_b, &bg.f1_w, &bg.f1_b, &bg.f2_w, &bg.f2_b,
            ] {
                out.extend_from_slice(&g.data);
            }
        }
        out.extend_from_slice(&g_lnf_g.data);
        out.extend_from_slice(&g_lnf_b.data);
        out.extend_from_slice(&g_head_w.data);
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
