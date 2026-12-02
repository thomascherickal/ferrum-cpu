//! The LlamaModel-to-GGUF serializer and its file writer.
use super::block::add_block;
use super::meta::{copy_metadata, stamp_file_type};
use super::tensors::{add_norm, add_tensor, add_weight_2d};
use crate::error::{InferError, Result};
use crate::fs_atomic::atomic_write;
use crate::gguf::Gguf;
use crate::gguf_write::builder::GgufBuilder;
use crate::gguf_write::quant::GgufQuant;
use crate::llm::LlamaModel;

/// Serialize a `LlamaModel` to GGUF bytes, carrying the source GGUF's metadata
/// (hyperparameters + tokenizer) forward verbatim. See module docs.
pub fn llama_gguf_bytes(model: &LlamaModel, source: &Gguf, quant: GgufQuant) -> Result<Vec<u8>> {
    let arch = source
        .architecture()
        .ok_or_else(|| InferError::Format("source GGUF missing general.architecture".into()))?
        .to_string();
    if arch != "llama" && arch != "qwen2" {
        return Err(InferError::Format(format!(
            "GGUF export supports llama/qwen2 only (source architecture = '{arch}')"
        )));
    }

    let mut b = GgufBuilder::new();

    copy_metadata(&mut b, source);
    // `general.file_type` / `general.quantization_version` are refreshed after
    // tensor emission, once we know whether the requested type was actually
    // used (block-alignment fallbacks can turn a k-quant request into F16).

    // 2. Tensors.
    let cfg = &model.cfg;
    // token_embd: Ferrum [vocab, dim] is already raw order; dims [dim, vocab].
    add_tensor(
        &mut b,
        "token_embd.weight",
        &model.tok_emb,
        cfg.model_dim, // block axis = fastest dim = model_dim
        &[cfg.model_dim as u64, cfg.vocab_size as u64],
        true,
        quant,
    );

    for (i, blk) in model.blocks.iter().enumerate() {
        add_block(&mut b, i, blk, source, quant);
    }

    add_norm(&mut b, "output_norm.weight", &model.final_norm.weight);
    // Llama 3.x RoPE frequency factors (1-D F32, never quantized). The scaling metadata
    // keys came across verbatim with the rest of the source metadata above.
    // ponytail: a linear factor changed in code (set_rope_scaling) is not written; the
    // source's keys are. Write the keys from `cfg.rope_scaling` if that use appears.
    if !cfg.rope_scaling.freq_factors.is_empty() {
        add_norm(&mut b, "rope_freqs.weight", &cfg.rope_scaling.freq_factors);
    }
    // Emit an explicit LM head only if the source had one (else tying is kept).
    if source.tensor("output.weight").is_some() {
        add_weight_2d(&mut b, "output.weight", &model.lm_head, quant);
    }

    stamp_file_type(&mut b, quant);

    Ok(b.into_bytes())
}

/// Write `llama_gguf_bytes` to a file (atomically — see `crate::fs_atomic`).
pub fn write_llama_gguf(
    model: &LlamaModel,
    source: &Gguf,
    quant: GgufQuant,
    path: &str,
) -> Result<()> {
    let bytes = llama_gguf_bytes(model, source, quant)?;
    atomic_write(path, &bytes)
}
