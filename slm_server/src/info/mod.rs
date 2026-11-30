//! What `/v1/info` reports about the loaded model.

use ferrum_core::{GenerativeSLM, Gguf, GgufTokenizer, LlamaModel, QKind, TokModel};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize)]
pub struct Info {
    pub params: usize,
    pub context_len: usize,
    pub vocab: usize,
    pub quant: String,
    pub tokenizer: String,
    pub model_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Describe `model`, loaded from `bytes` (hashed for `model_sha256`).
pub fn info_for(model: &GenerativeSLM, bytes: &[u8]) -> Info {
    Info {
        params: model.model.num_params(),
        context_len: model.meta.input_dim,
        vocab: model.meta.output_dim,
        quant: ferrum_core::loader::gguf_quant(bytes).unwrap_or_else(|_| "unknown".into()),
        tokenizer: if model.meta.tokenizer_state.is_empty() {
            "char".into()
        } else {
            "bpe".into()
        },
        model_sha256: sha256_hex(bytes),
    }
}

/// Describe an imported model: its parameter count (every tensor of the file), context and
/// vocabulary, the in-memory precision it computes at (`int4` / `int8` / `f32`, the
/// `--quant` it was loaded with), and its tokenizer family (`bpe` / `spm`).
pub(crate) fn info_for_imported(
    g: &Gguf,
    model: &LlamaModel,
    tok: &GgufTokenizer,
    prec: Option<QKind>,
    model_sha256: String,
) -> Info {
    Info {
        params: g.tensors.iter().map(|t| t.num_elements()).sum(),
        context_len: model.cfg.context_len,
        vocab: model.cfg.vocab_size,
        quant: match prec {
            Some(QKind::Int4) => "int4",
            Some(QKind::Int8) => "int8",
            None => "f32",
        }
        .into(),
        tokenizer: match tok.model() {
            TokModel::Bpe => "bpe",
            TokModel::Spm => "spm",
        }
        .into(),
        model_sha256,
    }
}

#[cfg(test)]
mod tests;
