//! Llama-family import: metadata to LlamaConfig, tensors to LlamaModel.
mod block;
mod dims;
mod linear;
mod meta;
mod steps;
mod transpose;

pub(crate) use self::transpose::transpose_2d;

use crate::error::Result;
use crate::gguf::Gguf;
use crate::llm::LlamaModel;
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
        let (arch, d) = self.llama_dims()?;
        let (vocab, tok_emb) = self.token_embedding(&arch, d.dim)?;
        // Every other metadata dim must match the weights it describes (checked
        // in `linear_from` / `rms_norm` before allocating), so the buffers the
        // model later sizes by them are bounded by the file too.
        let widths = d.attn_widths()?;
        let mut blocks = Vec::with_capacity(d.n_layers);
        for i in 0..d.n_layers {
            blocks.push(self.llama_block(i, &d, widths, prec)?);
        }
        let final_norm = self.rms_norm("output_norm.weight", d.dim, d.eps)?;
        let (lm_head, tied_head) = self.lm_head(&tok_emb, prec, d.dim, vocab)?;
        let mut model = LlamaModel {
            cfg: d.config(vocab),
            tok_emb,
            blocks,
            final_norm,
            lm_head,
            tied_head,
        };
        model.set_rope_scaling(d.rope_scaling)?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests;
