//! The per-layer step of `load_llama_prec`: one decoder block and its norms.
use super::dims::LlamaDims;
use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::Gguf;
use crate::llm::{Attention, FeedForward, LlamaBlock, RmsNorm};
use crate::quant::QKind;

impl Gguf {
    /// An RMSNorm whose weight must be exactly `dim` long.
    pub(super) fn rms_norm(&self, name: &str, dim: usize, eps: f32) -> Result<RmsNorm> {
        let w = self.dequant_named(name)?;
        if w.len() != dim {
            return Err(fmt(&format!("tensor '{name}' length is not {dim}")));
        }
        Ok(RmsNorm::new(w, eps))
    }

    /// Decoder block `i`; `widths` is the `(q_dim, kv_dim)` of [`LlamaDims::attn_widths`].
    pub(super) fn llama_block(
        &self,
        i: usize,
        d: &LlamaDims,
        (q_dim, kv_dim): (usize, usize),
        prec: Option<QKind>,
    ) -> Result<LlamaBlock> {
        let dim = d.dim;
        let p = format!("blk.{i}");
        self.refuse_block_biases(&p)?;
        let attn_norm = self.rms_norm(&format!("{p}.attn_norm.weight"), dim, d.eps)?;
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
        let wo = self.linear_from(&format!("{p}.attn_output.weight"), None, prec, q_dim, dim)?;
        let attn = Attention::new(
            wq,
            wk,
            wv,
            wo,
            d.n_heads,
            d.n_kv,
            d.head_dim,
            d.rope_dim,
            d.rope_base,
            d.rope_type,
        )?;
        let ffn_norm = self.rms_norm(&format!("{p}.ffn_norm.weight"), dim, d.eps)?;
        let lin = |s: &str, n_in: usize, n_out: usize| {
            self.linear_from(&format!("{p}.{s}.weight"), None, prec, n_in, n_out)
        };
        let gate = lin("ffn_gate", dim, d.ffn)?;
        let up = lin("ffn_up", dim, d.ffn)?;
        let down = lin("ffn_down", d.ffn, dim)?;
        Ok(LlamaBlock {
            attn_norm,
            attn,
            ffn_norm,
            ffn: FeedForward::new(gate, up, down),
        })
    }
}

impl LlamaDims {
    /// The query and key/value widths, `n_heads·head_dim` and `n_kv·head_dim`.
    pub(super) fn attn_widths(&self) -> Result<(usize, usize)> {
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| fmt("GGUF attention dims overflow"))
        };
        Ok((
            mul(self.n_heads, self.head_dim)?,
            mul(self.n_kv, self.head_dim)?,
        ))
    }
}
