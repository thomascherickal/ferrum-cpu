//! Assembling a block from built sublayers, and its shape accessors.
use super::TransformerBlock;
use crate::error::{InferError, Result};
use crate::layer::linear::Linear;
use crate::layer::norm::LayerNorm;
use std::cell::RefCell;

impl TransformerBlock {
    /// Assemble a block from already-constructed sublayers. Lets the loader feed
    /// in **quantized** projection Linears (int8/int4) so a transformer block —
    /// which holds the bulk of a large model's weights (≈12·d² per block) — stays
    /// quantized in memory instead of being expanded to f32.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        context_len: usize,
        num_heads: usize,
        embedding_dim: usize,
        ln1: LayerNorm,
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        out_proj: Linear,
        ln2: LayerNorm,
        ffn1: Linear,
        ffn2: Linear,
    ) -> Result<Self> {
        if context_len == 0 {
            return Err(InferError::DimMismatch("context_len must be > 0".into()));
        }
        if num_heads == 0 || !embedding_dim.is_multiple_of(num_heads) {
            return Err(InferError::DimMismatch(format!(
                "embedding_dim {embedding_dim} must be divisible by num_heads {num_heads}"
            )));
        }
        Ok(Self {
            ln1,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            ln2,
            ffn1,
            ffn2,
            context_len,
            num_heads,
            embedding_dim,
            last_attention: RefCell::new(Vec::new()),
        })
    }

    /// Context length the block was built for.
    pub fn context_len(&self) -> usize {
        self.context_len
    }
    /// Number of attention heads.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }
    /// Width of the residual stream.
    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }
    /// Width of the feed-forward hidden layer.
    pub fn hidden_dim(&self) -> usize {
        self.ffn1.out_features()
    }
}
