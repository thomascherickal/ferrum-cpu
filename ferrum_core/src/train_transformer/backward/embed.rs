//! The embedding tables' gradients (the mirror of `forward::embed`).

use crate::tensor::Tensor;
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Scatter-add the input-row gradients `dx` ([B·T, C]) of `tokens` into fresh token and
    /// position gradient tables (row `r` used position `r % context_len`).
    pub(super) fn embed_grads(&self, tokens: &[usize], dx: &Tensor) -> (Vec<f32>, Vec<f32>) {
        let (t, c) = (self.context_len, self.embed_dim);
        let mut g_tok = vec![0.0f32; self.tok_emb.data.data.len()];
        let mut g_pos = vec![0.0f32; self.pos_emb.data.data.len()];
        for (r, &tok) in tokens.iter().enumerate() {
            let xb = r * c;
            let tb = tok * c;
            let pb = (r % t) * c;
            for d in 0..c {
                g_tok[tb + d] += dx.data[xb + d];
                g_pos[pb + d] += dx.data[xb + d];
            }
        }
        (g_tok, g_pos)
    }
}
