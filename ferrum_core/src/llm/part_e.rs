use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// SwiGLU feed-forward
// ─────────────────────────────────────────────────────────────────────────────
/// SwiGLU gated FFN: `down( silu(gate(x)) ⊙ up(x) )`.
#[derive(Clone, Debug)]
pub struct FeedForward {
    /// Gate projection, passed through SiLU.
    pub gate: Linear,
    /// Up projection, multiplied element-wise with the activated gate.
    pub up: Linear,
    /// Down projection back to the model width.
    pub down: Linear,
}

impl FeedForward {
    /// Assemble the FFN from its three projections.
    pub fn new(gate: Linear, up: Linear, down: Linear) -> Self {
        Self { gate, up, down }
    }

    /// Apply the FFN to every row of a `[rows, model_dim]` tensor.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?;
        let u = self.up.forward(x)?;
        let h: Vec<f32> = g
            .data
            .iter()
            .zip(&u.data)
            .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
            .collect();
        let (rows, ffn) = g.matrix_dims()?;
        self.down.forward(&Tensor::matrix(rows, ffn, h)?)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Decoder block
// ─────────────────────────────────────────────────────────────────────────────
/// A pre-norm Llama/Qwen decoder block:
/// `h = x + attn(rmsnorm(x))`, then `out = h + ffn(rmsnorm(h))`.
#[derive(Clone, Debug)]
pub struct LlamaBlock {
    /// RMS norm applied before attention.
    pub attn_norm: RmsNorm,
    /// Grouped-query attention sub-layer.
    pub attn: Attention,
    /// RMS norm applied before the FFN.
    pub ffn_norm: RmsNorm,
    /// SwiGLU feed-forward sub-layer.
    pub ffn: FeedForward,
}

impl LlamaBlock {
    /// Incremental one-token forward at position `pos`, updating `cache`.
    pub fn forward_one(&self, x: &[f32], pos: usize, cache: &mut KvLayer) -> Result<Vec<f32>> {
        let dim = x.len();
        let mut normed = vec![0.0f32; dim];
        self.attn_norm.forward_row(x, &mut normed);
        let a = self.attn.forward_one(&normed, pos, cache)?;
        let h: Vec<f32> = (0..dim).map(|i| x[i] + a[i]).collect();
        let mut normed2 = vec![0.0f32; dim];
        self.ffn_norm.forward_row(&h, &mut normed2);
        let f = self.ffn.forward(&Tensor::matrix(1, dim, normed2)?)?;
        Ok((0..dim).map(|i| h[i] + f.data[i]).collect())
    }

    /// Full-sequence forward (prefill / cross-check).
    pub fn forward_full(&self, x: &Tensor) -> Result<Tensor> {
        let (seq, dim) = x.matrix_dims()?;
        let n1 = self.attn_norm.forward(x)?;
        let a = self.attn.forward_full(&n1)?;
        // ponytail: the vec has exactly seq * dim elements, so this cannot fail.
        let h = Tensor::matrix(
            seq,
            dim,
            (0..seq * dim).map(|i| x.data[i] + a.data[i]).collect(),
        )
        .expect("seq * dim elements");
        let n2 = self.ffn_norm.forward(&h)?;
        let f = self.ffn.forward(&n2)?;
        Tensor::matrix(
            seq,
            dim,
            (0..seq * dim).map(|i| h.data[i] + f.data[i]).collect(),
        )
    }
}
