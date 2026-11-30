//! Quantization-aware training: snapshot, Q8_0 snap, and restore of master weights.
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Copy of every parameter tensor's data (the fp32 master weights).
    pub(crate) fn snapshot_weights(&mut self) -> Vec<Vec<f32>> {
        self.param_tensors_mut()
            .iter()
            .map(|t| t.data.clone())
            .collect()
    }

    /// Snap exactly the tensors the GGUF writer stores as Q8_0 onto their
    /// Q8_0 values (32-blocks, f16 scale, same axis as GGML): the token
    /// embedding along its rows, `[in, out]` weights down each column, the
    /// untied head likewise. 1-D params, the position embedding (GGUF keeps
    /// `position_embd` F32, the llama-quantize convention) and matrices whose
    /// GGML row length is not a multiple of 32 (stored F32) are left alone.
    /// With weight tying the head is re-mirrored from the snapped embedding.
    pub(crate) fn fake_quantize_weights(&mut self) {
        use crate::quant::{fake_quantize_q8_0_cols, fake_quantize_q8_0_rows};
        let e = self.embed_dim;
        fake_quantize_q8_0_rows(&mut self.tok_emb.data.data, e);
        for b in &mut self.blocks {
            for w in [
                &mut b.q_w,
                &mut b.k_w,
                &mut b.v_w,
                &mut b.o_w,
                &mut b.f1_w,
                &mut b.f2_w,
            ] {
                let (rows, cols) = (w.data.shape[0], w.data.shape[1]);
                fake_quantize_q8_0_cols(&mut w.data.data, rows, cols);
            }
        }
        if self.tie_weights {
            self.sync_tied_head();
        } else {
            let v = self.vocab_size;
            fake_quantize_q8_0_cols(&mut self.head_w.data.data, e, v);
        }
    }

    /// Restore master weights captured by [`TransformerNet::snapshot_weights`].
    pub(crate) fn restore_weights(&mut self, snapshot: &[Vec<f32>]) {
        for (t, s) in self.param_tensors_mut().into_iter().zip(snapshot) {
            t.data.copy_from_slice(s);
        }
    }
}

#[cfg(test)]
mod tests;
