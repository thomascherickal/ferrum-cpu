//! Llama-family import: metadata to LlamaConfig, tensors to LlamaModel.
use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::header::bounded;
use crate::gguf::Gguf;
use crate::layer::Linear;
use crate::llm::{
    Attention, FeedForward, LlamaBlock, LlamaConfig, LlamaModel, RmsNorm, RopeScaling, RopeType,
};
use crate::quant::{QKind, QWeight};

/// A `[n_in, n_out]` [`Linear`] from f32 weights, packed to `prec` when given.
fn make_linear(
    n_in: usize,
    n_out: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
    prec: Option<QKind>,
) -> Result<Linear> {
    match prec {
        Some(kind) => {
            Linear::quantized(n_in, n_out, QWeight::from_f32(&w, n_in, n_out, kind), bias)
        }
        None => Linear::new(n_in, n_out, w, bias),
    }
}

impl Gguf {
    fn meta_usize(&self, key: &str) -> Result<usize> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| fmt(&format!("GGUF missing/invalid metadata '{key}'")))
    }

    fn meta_opt_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    fn meta_f32_or(&self, key: &str, default: f32) -> f32 {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .unwrap_or(default)
    }

    /// RoPE scaling as llama.cpp reads it: the `rope_freqs.weight` factors (Llama 3.x) and
    /// `linear` scaling (`{arch}.rope.scaling.factor`, legacy `{arch}.rope.scale_linear`; a
    /// factor with no type is linear, as in llama.cpp). Every other type (`yarn`, `longrope`,
    /// ...) and a non-1 `attn_factor` are refused: running them unscaled would be silently wrong.
    fn rope_scaling(&self, arch: &str, rope_dim: usize) -> Result<RopeScaling> {
        let key = |k: &str| format!("{arch}.rope.{k}");
        let factor = self
            .metadata
            .get(&key("scaling.factor"))
            .or_else(|| self.metadata.get(&key("scale_linear")))
            .and_then(|v| v.as_f32());
        let ty = match self.metadata.get(&key("scaling.type")) {
            Some(v) => v
                .as_str()
                .ok_or_else(|| fmt(&format!("'{}' is not a string", key("scaling.type"))))?,
            None => "linear",
        };
        // llama.cpp: a factor of 0 (or none) means no scaling.
        let factor = factor.filter(|&f| f != 0.0).unwrap_or(1.0);
        let linear_factor = match ty {
            "linear" => factor,
            "none" if factor == 1.0 => 1.0,
            "none" => {
                return Err(fmt(&format!(
                    "'{}' is \"none\" but the scaling factor is {factor}",
                    key("scaling.type")
                )))
            }
            other => {
                return Err(fmt(&format!(
                    "RoPE scaling type '{other}' is not supported: Ferrum implements \
                     none, linear and rope_freqs.weight (yarn and longrope are refused)"
                )))
            }
        };
        let attn = self.meta_f32_or(&key("scaling.attn_factor"), 1.0);
        if attn != 1.0 {
            return Err(fmt(&format!(
                "RoPE scaling attn_factor {attn} is not supported (only 1.0)"
            )));
        }
        let freq_factors = match self.tensor("rope_freqs.weight") {
            Some(t) if t.dims != [(rope_dim / 2) as u64] => {
                return Err(fmt(&format!(
                    "rope_freqs.weight has dims {:?}, expected [{}] (rope_dim / 2)",
                    t.dims,
                    rope_dim / 2
                )))
            }
            Some(t) => self.dequantize(t)?,
            None => Vec::new(),
        };
        Ok(RopeScaling {
            freq_factors,
            linear_factor,
        })
    }

    fn dequant_named(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| fmt(&format!("GGUF tensor '{name}' not found")))?;
        self.dequantize(t)
    }

    /// Import a 2-D weight tensor as a Ferrum [`Linear`], transposing GGUF's
    /// `[n_out, n_in]` storage into Ferrum's `[n_in, n_out]`. With `prec =
    /// Some(kind)` the matrix is packed to in-memory int4/int8; with `prec =
    /// None` it is kept full **f32** — the precision-preserving import (G-Q) that
    /// avoids re-quantizing an already-quantized GGUF onto Ferrum's coarser
    /// per-row grid, at the cost of resident RAM. An optional bias is loaded if
    /// present. The tensor must be exactly `[n_in, n_out]` (the shape the
    /// metadata implies), checked before anything is allocated, which ties
    /// every metadata dim the model later sizes buffers by to real weights.
    fn linear_from(
        &self,
        name: &str,
        bias_name: Option<&str>,
        prec: Option<QKind>,
        n_in: usize,
        n_out: usize,
    ) -> Result<Linear> {
        let t = self
            .tensor(name)
            .ok_or_else(|| fmt(&format!("GGUF tensor '{name}' not found")))?
            .clone();
        if t.dims != [n_in as u64, n_out as u64] {
            return Err(fmt(&format!(
                "tensor '{name}' has dims {:?}, expected [{n_in}, {n_out}] from the metadata",
                t.dims
            )));
        }
        let flat = self.dequantize(&t)?; // row-major [n_out, n_in]
        let w = transpose_2d(&flat, n_out, n_in); // → [n_in, n_out]
        let bias = bias_name.and_then(|b| self.tensor(b)).cloned();
        let has_bias = bias.is_some();
        let bias = match bias {
            Some(bt) => self.dequantize(&bt)?,
            None => vec![0.0; n_out],
        };
        if bias.len() != n_out {
            return Err(fmt(&format!("bias for '{name}' has wrong length")));
        }
        let lin = make_linear(n_in, n_out, w, bias, prec)?;
        // No bias tensor in the file: the zero bias is a placeholder, never a parameter.
        Ok(if has_bias { lin } else { lin.into_bias_free() })
    }

    /// Build a runnable [`LlamaModel`] from a `llama`- or `qwen2`-architecture
    /// GGUF, packing weight matrices to `kind` (int4/int8) in memory.
    ///
    /// RoPE is [`RopeType::Norm`] for llama (llama.cpp's conversion permutes Q/K
    /// for it) and [`RopeType::Neox`] for qwen2 (as in llama.cpp). Other architectures are rejected. Bit-exact parity with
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
            let w = transpose_2d(&tok_emb, vocab, dim); // [vocab,dim] → [dim,vocab]
            make_linear(dim, vocab, w, vec![0.0; vocab], prec)?.into_bias_free()
        };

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

/// Transpose a row-major `[rows, cols]` matrix to `[cols, rows]`.
pub(crate) fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

#[cfg(test)]
mod tests;
