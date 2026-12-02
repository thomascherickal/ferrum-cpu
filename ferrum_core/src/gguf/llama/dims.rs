//! The metadata step of `load_llama_prec`: every shape and hyperparameter the
//! block loop, the head and the config read, parsed once.
use crate::error::Result;
use crate::gguf::header::bounded;
use crate::gguf::Gguf;
use crate::llm::{LlamaConfig, RopeScaling, RopeType};

/// The parsed `{arch}.*` metadata of a llama/qwen2 GGUF.
pub(super) struct LlamaDims {
    pub(super) dim: usize,
    pub(super) n_layers: usize,
    pub(super) n_heads: usize,
    pub(super) n_kv: usize,
    pub(super) ffn: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dim: usize,
    pub(super) rope_base: f32,
    pub(super) rope_type: RopeType,
    pub(super) rope_scaling: RopeScaling,
    pub(super) eps: f32,
    pub(super) ctx: usize,
}

impl Gguf {
    /// Read the architecture metadata, in the loader's original order.
    pub(super) fn llama_dims(&self) -> Result<(String, LlamaDims)> {
        let (arch, rope_type) = self.llama_arch()?;
        let dim = self.meta_usize(&format!("{arch}.embedding_length"))?;
        // Each layer needs nine tensors, so the tensor count bounds the
        // layer count before it sizes `blocks`.
        let n_layers = bounded(
            self.meta_usize(&format!("{arch}.block_count"))?,
            self.tensors.len(),
            "block_count",
        )?;
        let n_heads = self.meta_usize(&format!("{arch}.attention.head_count"))?;
        let n_kv = self
            .meta_opt_usize(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(n_heads);
        let ffn = self.meta_usize(&format!("{arch}.feed_forward_length"))?;
        let head_dim = self
            .meta_opt_usize(&format!("{arch}.attention.key_length"))
            .unwrap_or(dim / n_heads.max(1));
        let rope_dim = self
            .meta_opt_usize(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim);
        let rope_base = self.meta_f32_or(&format!("{arch}.rope.freq_base"), 10000.0);
        let rope_scaling = self.rope_scaling(&arch, rope_dim)?;
        let eps = self.meta_f32_or(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        let ctx = self
            .meta_opt_usize(&format!("{arch}.context_length"))
            .unwrap_or(2048);
        let d = LlamaDims {
            dim,
            n_layers,
            n_heads,
            n_kv,
            ffn,
            head_dim,
            rope_dim,
            rope_base,
            rope_type,
            rope_scaling,
            eps,
            ctx,
        };
        Ok((arch, d))
    }
}

impl LlamaDims {
    /// The model config; RoPE scaling stays default, `set_rope_scaling` applies it.
    pub(super) fn config(&self, vocab: usize) -> LlamaConfig {
        LlamaConfig {
            vocab_size: vocab,
            model_dim: self.dim,
            n_layers: self.n_layers,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv,
            head_dim: self.head_dim,
            ffn_dim: self.ffn,
            rope_dim: self.rope_dim,
            rope_base: self.rope_base,
            rope_type: self.rope_type,
            rope_scaling: RopeScaling::default(),
            norm_eps: self.eps,
            context_len: self.ctx,
        }
    }
}
