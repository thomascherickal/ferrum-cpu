use super::*;

/// Owned gradient tensors for one `BlockT`, produced by
/// [`TransformerNet::backward_grads`] so a worker can compute gradients without
/// mutating (or cloning) the shared parameters. Fields mirror `BlockT`.
pub(in super::super) struct BlockGrads {
    pub(in super::super) ln1_g: Tensor,
    pub(in super::super) ln1_b: Tensor,
    pub(in super::super) q_w: Tensor,
    pub(in super::super) q_b: Tensor,
    pub(in super::super) k_w: Tensor,
    pub(in super::super) k_b: Tensor,
    pub(in super::super) v_w: Tensor,
    pub(in super::super) v_b: Tensor,
    pub(in super::super) o_w: Tensor,
    pub(in super::super) o_b: Tensor,
    pub(in super::super) ln2_g: Tensor,
    pub(in super::super) ln2_b: Tensor,
    pub(in super::super) f1_w: Tensor,
    pub(in super::super) f1_b: Tensor,
    pub(in super::super) f2_w: Tensor,
    pub(in super::super) f2_b: Tensor,
}

pub(in super::super) struct BlockCache {
    pub(in super::super) xhat1: Tensor,
    pub(in super::super) inv_std1: Vec<f32>,
    pub(in super::super) norm1: Tensor,
    pub(in super::super) q: Tensor,
    pub(in super::super) k: Tensor,
    pub(in super::super) v: Tensor,
    pub(in super::super) probs: Vec<f32>, // [B·H·T·T]
    pub(in super::super) concat: Tensor,  // attention head outputs before out_proj [M, C]
    pub(in super::super) xhat2: Tensor,
    pub(in super::super) inv_std2: Vec<f32>,
    pub(in super::super) norm2: Tensor,
    /// FFN-1 pre-activation [M, hidden].
    pub(in super::super) h_pre: Tensor,
    /// FFN-2 input [M, hidden]: GELU(h) — or, when dropout is active, the
    /// dropped-and-scaled hidden `GELU(h) ⊙ mask`.
    pub(in super::super) h_act: Tensor,
    /// Inverted-dropout mask×scale applied to the GELU output (T7), present only when
    /// dropout was active for this forward; `None` means no dropout.
    pub(in super::super) ffn_dropout: Option<Vec<f32>>,
}
