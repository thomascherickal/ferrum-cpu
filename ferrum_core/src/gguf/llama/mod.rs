//! Llama-family import: metadata to LlamaConfig, tensors to LlamaModel.
mod linear;
mod meta;
mod steps;
mod transpose;

pub(crate) use self::transpose::transpose_2d;

use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::header::bounded;
use crate::gguf::Gguf;
use crate::llm::{
    Attention, FeedForward, LlamaBlock, LlamaConfig, LlamaModel, RmsNorm, RopeScaling,
};
use crate::quant::QKind;

impl Gguf {
    /// Build a runnable [`LlamaModel`] from a `llama`- or `qwen2`-architecture
    /// GGUF, packing weight matrices to `kind` (int4/int8) in memory.
    ///
    /// RoPE is [`RopeType::Norm`](crate::llm::RopeType::Norm) for llama (llama.cpp's conversion permutes Q/K
    /// for it) and [`RopeType::Neox`](crate::llm::RopeType::Neox) for qwen2 (as in llama.cpp). Other architectures are rejected. Bit-exact parity with
    /// llama.cpp on a real checkpoint is not asserted (it needs the actual file),
    /// but the metadata/tensor mapping, the transpose, and the dequant are all
    /// unit-covered, and the resulting model's cached decode matches its own full
    /// forward.
    pub fn load_llama(&self, kind: QKind) -> Result<LlamaModel> {
        self.load_llama_prec(Some(kind))
    }

    /// Like [`Self::load_llama`] but with explicit import precision: `Some(kind)`
    /// packs weights to in-memory int4/int8 (smaller, doubly-quantized);
    /// `None` keeps them full f32 (G-Q: no second quantization, larger RAM).
    pub fn load_llama_prec(&self, prec: Option<QKind>) -> Result<LlamaModel> {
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

        let (vocab, tok_emb) = self.token_embedding(&arch, dim)?;
        // Every other metadata dim must match the weights it describes (checked
        // in `linear_from` / `norm` before allocating), so the buffers the
        // model later sizes by them are bounded by the file too.
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| fmt("GGUF attention dims overflow"))
        };
        let (q_dim, kv_dim) = (mul(n_heads, head_dim)?, mul(n_kv, head_dim)?);
        let norm = |name: &str| -> Result<RmsNorm> {
            let w = self.dequant_named(name)?;
            if w.len() != dim {
                return Err(fmt(&format!("tensor '{name}' length is not {dim}")));
            }
            Ok(RmsNorm::new(w, eps))
        };

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            self.refuse_block_biases(&p)?;
            let attn_norm = norm(&format!("{p}.attn_norm.weight"))?;
            // Qwen2 carries q/k/v biases; Llama does not (loaded only if present).
            let qkv = |s: &str, n_out: usize| {
                self.linear_from(
                    &format!("{p}.attn_{s}.weight"),
                    Some(&format!("{p}.attn_{s}.bias")),
                    prec,
                    dim,
                    n_out,
                )
            };
            let (wq, wk, wv) = (qkv("q", q_dim)?, qkv("k", kv_dim)?, qkv("v", kv_dim)?);
            let wo =
                self.linear_from(&format!("{p}.attn_output.weight"), None, prec, q_dim, dim)?;
            let attn = Attention::new(
                wq, wk, wv, wo, n_heads, n_kv, head_dim, rope_dim, rope_base, rope_type,
            )?;
            let ffn_norm = norm(&format!("{p}.ffn_norm.weight"))?;
            let lin = |s: &str, n_in: usize, n_out: usize| {
                self.linear_from(&format!("{p}.{s}.weight"), None, prec, n_in, n_out)
            };
            let gate = lin("ffn_gate", dim, ffn)?;
            let up = lin("ffn_up", dim, ffn)?;
            let down = lin("ffn_down", ffn, dim)?;
            blocks.push(LlamaBlock {
                attn_norm,
                attn,
                ffn_norm,
                ffn: FeedForward::new(gate, up, down),
            });
        }

        let final_norm = norm("output_norm.weight")?;
        let (lm_head, tied_head) = self.lm_head(&tok_emb, prec, dim, vocab)?;

        let cfg = LlamaConfig {
            vocab_size: vocab,
            model_dim: dim,
            n_layers,
            n_heads,
            n_kv_heads: n_kv,
            head_dim,
            ffn_dim: ffn,
            rope_dim,
            rope_base,
            rope_type,
            rope_scaling: RopeScaling::default(),
            norm_eps: eps,
            context_len: ctx,
        };
        let mut model = LlamaModel {
            cfg,
            tok_emb,
            blocks,
            final_norm,
            lm_head,
            tied_head,
        };
        model.set_rope_scaling(rope_scaling)?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests;
