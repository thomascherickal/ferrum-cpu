//! Named steps of `load_llama_prec`: architecture, embedding, bias guard, LM head.
use super::linear::make_linear;
use super::transpose_2d;
use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::Gguf;
use crate::layer::Linear;
use crate::llm::RopeType;
use crate::quant::QKind;

impl Gguf {
    /// The architecture name and its RoPE type; errors unless llama or qwen2.
    pub(super) fn llama_arch(&self) -> Result<(String, RopeType)> {
        let arch = self
            .architecture()
            .ok_or_else(|| fmt("GGUF missing general.architecture"))?
            .to_string();
        if arch != "llama" && arch != "qwen2" {
            return Err(fmt(&format!(
                "architecture '{arch}' is not supported by load_llama (llama / qwen2 only)"
            )));
        }
        // llama.cpp: qwen2 is a NEOX-rope arch (its Q/K are not permuted at conversion).
        let rope_type = if arch == "qwen2" {
            RopeType::Neox
        } else {
            RopeType::Norm
        };
        Ok((arch, rope_type))
    }

    /// The token embedding (kept f32) and the vocabulary size it implies.
    pub(super) fn token_embedding(&self, arch: &str, dim: usize) -> Result<(usize, Vec<f32>)> {
        // Token embedding: GGUF `[dim, vocab]` (ne) → row-major `[vocab, dim]`,
        // which is exactly the lookup layout LlamaModel wants. Kept f32.
        let emb_t = self
            .tensor("token_embd.weight")
            .ok_or_else(|| fmt("GGUF missing token_embd.weight"))?;
        let vocab = if emb_t.dims.len() == 2 {
            emb_t.dims[1] as usize
        } else {
            self.meta_usize(&format!("{arch}.vocab_size"))?
        };
        // The (file-bounded) embedding must be exactly [dim, vocab]: this ties
        // both to real data before the tied LM head allocates by them.
        let emb_ok = match emb_t.dims[..] {
            [d, v] => d == dim as u64 && v == vocab as u64,
            _ => vocab.checked_mul(dim) == Some(emb_t.num_elements()),
        };
        if !emb_ok || vocab == 0 || dim == 0 {
            return Err(fmt("token_embd.weight size does not match vocab × dim"));
        }
        let tok_emb = self.dequantize(emb_t)?;
        Ok((vocab, tok_emb))
    }

    /// Refuse a bias on any block projection other than q/k/v.
    pub(super) fn refuse_block_biases(&self, p: &str) -> Result<()> {
        // Ferrum loads biases only for q/k/v (the qwen2 convention). A file
        // carrying a bias on any other projection would run silently wrong
        // with that bias dropped — refuse loudly instead.
        for stem in ["attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            let bname = format!("{p}.{stem}.bias");
            if self.tensor(&bname).is_some() {
                return Err(fmt(&format!(
                    "GGUF tensor '{bname}' is not supported: Ferrum loads biases \
                         only for attn_q/attn_k/attn_v"
                )));
            }
        }
        Ok(())
    }

    /// The LM head and whether it is tied to the token embedding.
    pub(super) fn lm_head(
        &self,
        tok_emb: &[f32],
        prec: Option<QKind>,
        dim: usize,
        vocab: usize,
    ) -> Result<(Linear, bool)> {
        // Same rule for the LM head: a bias there is never loaded, so refuse it.
        if self.tensor("output.bias").is_some() {
            return Err(fmt(
                "GGUF tensor 'output.bias' is not supported: Ferrum loads biases \
                 only for attn_q/attn_k/attn_v",
            ));
        }
        // LM head: explicit `output.weight`, or tied to the token embedding.
        let tied_head = self.tensor("output.weight").is_none();
        let lm_head = if !tied_head {
            self.linear_from("output.weight", None, prec, dim, vocab)?
        } else {
            let w = transpose_2d(tok_emb, vocab, dim); // [vocab,dim] → [dim,vocab]
            make_linear(dim, vocab, w, vec![0.0; vocab], prec)?.into_bias_free()
        };
        Ok((lm_head, tied_head))
    }
}
