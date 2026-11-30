//! The training forward's input: token plus learned-position embedding.

use crate::error::{InferError, Result};
use crate::tensor::Tensor;
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Token + positional embedding of `tokens` as a [B·T, C] matrix (row `r` uses position
    /// `r % context_len`). A token outside the vocabulary is an error.
    pub(super) fn embed(&self, tokens: &[usize]) -> Result<Tensor> {
        let (t, m, c) = (self.context_len, tokens.len(), self.embed_dim);
        let mut x = vec![0.0f32; m * c];
        for (r, &tok) in tokens.iter().enumerate() {
            if tok >= self.vocab_size {
                return Err(InferError::DimMismatch(format!(
                    "token {tok} out of range for vocab {}",
                    self.vocab_size
                )));
            }
            let tb = tok * c;
            let pb = (r % t) * c;
            let xb = r * c;
            for d in 0..c {
                x[xb + d] = self.tok_emb.data.data[tb + d] + self.pos_emb.data.data[pb + d];
            }
        }
        Tensor::matrix(m, c, x)
    }
}
