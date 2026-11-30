use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// Model
// ─────────────────────────────────────────────────────────────────────────────
/// Shape/hyperparameters of a [`LlamaModel`].
#[derive(Clone, Debug)]
pub struct LlamaConfig {
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Width of the residual stream.
    pub model_dim: usize,
    /// Number of decoder blocks.
    pub n_layers: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads (divides `n_heads`).
    pub n_kv_heads: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Hidden width of the SwiGLU FFN.
    pub ffn_dim: usize,
    /// Number of leading dimensions of each head that RoPE rotates (even, at most `head_dim`).
    pub rope_dim: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// RoPE pairing convention (NORM or NEOX).
    pub rope_type: RopeType,
    /// Frequency scaling from the GGUF (unscaled by default). Set it with
    /// [`LlamaModel::set_rope_scaling`], which keeps every block's attention in step.
    pub rope_scaling: RopeScaling,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    /// Maximum context length in tokens.
    pub context_len: usize,
}

/// All layers' KV caches, plus the absolute position of the next token.
pub struct LlamaCache {
    pub(super) layers: Vec<KvLayer>,
    pub(super) pos: usize,
}

impl LlamaCache {
    /// An empty cache for a model with `n_layers` blocks, positioned at 0.
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: vec![KvLayer::default(); n_layers],
            pos: 0,
        }
    }
    /// Drop every cached position and reset the position to 0.
    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
        self.pos = 0;
    }
    /// Absolute position of the next token to be processed.
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// A runnable Llama/Qwen-family decoder model (standalone — not a [`crate::model::Sequential`]).
pub struct LlamaModel {
    /// Hyperparameters the model was built with.
    pub cfg: LlamaConfig,
    /// Token embedding table, `[vocab, model_dim]` row-major (kept f32 in memory).
    pub tok_emb: Vec<f32>,
    /// The decoder blocks, in order.
    pub blocks: Vec<LlamaBlock>,
    /// Final RMS norm applied before the LM head.
    pub final_norm: RmsNorm,
    /// LM head `[model_dim, vocab]` (may be tied to the embedding).
    pub lm_head: Linear,
    /// The head is the transpose of `tok_emb` (the GGUF had no `output.weight`).
    /// Training then keeps ONE shared parameter (`tok_emb`) and re-derives the
    /// head from it via [`LlamaModel::sync_tied_head`], so the trained model is
    /// exactly what a tied GGUF can hold.
    pub tied_head: bool,
}
