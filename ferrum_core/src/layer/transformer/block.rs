//! The transformer block's fields and its constructor from flat weights.
use crate::error::{InferError, Result};
use crate::layer::linear::Linear;
use crate::layer::norm::LayerNorm;
use std::cell::RefCell;

/// A Decoder-Only Causal Transformer block containing:
///   LayerNorm -> Causal Multi-Head Self-Attention -> Residual
///   -> LayerNorm -> Feed-Forward Network -> Residual
pub struct TransformerBlock {
    /// Pre-attention layer norm.
    pub ln1: LayerNorm,
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Attention output projection.
    pub out_proj: Linear,
    /// Pre-FFN layer norm.
    pub ln2: LayerNorm,
    /// First feed-forward projection (`embedding_dim` to `hidden_dim`).
    pub ffn1: Linear,
    /// Second feed-forward projection (`hidden_dim` to `embedding_dim`).
    pub ffn2: Linear,
    pub(super) context_len: usize,
    pub(super) num_heads: usize,
    pub(super) embedding_dim: usize,
    /// Attention weights of the last full forward pass, flat `[batch, heads, t, t]` row-major; empty before the first pass. Kept for visualisation.
    pub last_attention: RefCell<Vec<f32>>,
}

impl TransformerBlock {
    #[allow(clippy::too_many_arguments)]
    /// Build a block from its flat weights; errors if `context_len` is 0 or `embedding_dim` is not divisible by `num_heads`. The FFN hidden width is the length of `ffn1_b`.
    pub fn new(
        context_len: usize,
        num_heads: usize,
        embedding_dim: usize,
        ln1_g: Vec<f32>,
        ln1_b: Vec<f32>,
        q_w: Vec<f32>,
        q_b: Vec<f32>,
        k_w: Vec<f32>,
        k_b: Vec<f32>,
        v_w: Vec<f32>,
        v_b: Vec<f32>,
        out_w: Vec<f32>,
        out_b: Vec<f32>,
        ln2_g: Vec<f32>,
        ln2_b: Vec<f32>,
        ffn1_w: Vec<f32>,
        ffn1_b: Vec<f32>,
        ffn2_w: Vec<f32>,
        ffn2_b: Vec<f32>,
    ) -> Result<Self> {
        if context_len == 0 {
            return Err(InferError::DimMismatch("context_len must be > 0".into()));
        }
        if num_heads == 0 || !embedding_dim.is_multiple_of(num_heads) {
            return Err(InferError::DimMismatch(format!(
                "embedding_dim {embedding_dim} must be divisible by num_heads {num_heads}"
            )));
        }
        vprintln!(
            "[layer::TransformerBlock::new] ctx={}, heads={}, dim={}, hidden={}",
            context_len,
            num_heads,
            embedding_dim,
            ffn1_b.len()
        );

        let ln1 = LayerNorm::new(embedding_dim, ln1_g, ln1_b)?;
        let q_proj = Linear::new(embedding_dim, embedding_dim, q_w, q_b)?;
        let k_proj = Linear::new(embedding_dim, embedding_dim, k_w, k_b)?;
        let v_proj = Linear::new(embedding_dim, embedding_dim, v_w, v_b)?;
        let out_proj = Linear::new(embedding_dim, embedding_dim, out_w, out_b)?;
        let ln2 = LayerNorm::new(embedding_dim, ln2_g, ln2_b)?;
        let hidden_dim = ffn1_b.len();
        let ffn1 = Linear::new(embedding_dim, hidden_dim, ffn1_w, ffn1_b)?;
        let ffn2 = Linear::new(hidden_dim, embedding_dim, ffn2_w, ffn2_b)?;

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
}
