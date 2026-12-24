use super::*;

/// Grouped-query causal self-attention. `n_kv_heads ≤ n_heads`; each KV head is
/// shared by `n_heads / n_kv_heads` query heads.
#[derive(Clone, Debug)]
pub struct Attention {
    /// Query projection (`n_heads * head_dim` outputs).
    pub wq: Linear,
    /// Key projection (`n_kv_heads * head_dim` outputs).
    pub wk: Linear,
    /// Value projection (`n_kv_heads * head_dim` outputs).
    pub wv: Linear,
    /// Attention output projection.
    pub wo: Linear,
    pub(super) n_heads: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dim: usize,
    pub(super) rope_base: f32,
    pub(super) rope_type: RopeType,
    pub(super) rope_scaling: RopeScaling,
}

impl Attention {
    /// Build a GQA attention layer with unscaled RoPE; errors if `n_heads` is not a multiple of `n_kv_heads`, or `rope_dim` is odd or larger than `head_dim`. Use [`LlamaModel::set_rope_scaling`] to change the scaling.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        rope_base: f32,
        rope_type: RopeType,
    ) -> Result<Self> {
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(InferError::DimMismatch(format!(
                "n_heads {n_heads} and head_dim {head_dim} must be > 0 and n_heads a multiple of n_kv_heads {n_kv_heads}"
            )));
        }
        if rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(InferError::DimMismatch(format!(
                "rope_dim {rope_dim} must be even and ≤ head_dim {head_dim}"
            )));
        }
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rope_type,
            rope_scaling: RopeScaling::default(),
        })
    }

    pub(super) fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub(super) fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Project a `[1, model_dim]` row to RoPE'd q (`[q_dim]`) and k/v (`[kv_dim]`).
    pub(super) fn project(&self, x: &Tensor, pos: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut q = self.wq.forward(x)?.data;
        let mut k = self.wk.forward(x)?.data;
        let v = self.wv.forward(x)?.data;
        apply_rope(
            &mut q,
            self.n_heads,
            self.head_dim,
            self.rope_dim,
            pos,
            self.rope_base,
            self.rope_type,
            &self.rope_scaling,
        );
        apply_rope(
            &mut k,
            self.n_kv_heads,
            self.head_dim,
            self.rope_dim,
            pos,
            self.rope_base,
            self.rope_type,
            &self.rope_scaling,
        );
        Ok((q, k, v))
    }
}
