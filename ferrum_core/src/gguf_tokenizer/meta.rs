//! Reading tokenizer settings from the GGUF metadata table.
use super::TokModel;
use crate::gguf::{Gguf, MetaValue};

pub(super) fn string_array(g: &Gguf, key: &str) -> Option<Vec<String>> {
    match g.meta(key) {
        Some(MetaValue::Array(items)) => Some(
            items
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect(),
        ),
        _ => None,
    }
}

/// `tokenizer.ggml.add_bos_token`, or llama.cpp's default for the model family.
pub(super) fn add_bos_flag(g: &Gguf, model: TokModel) -> bool {
    match g.meta("tokenizer.ggml.add_bos_token") {
        Some(MetaValue::Bool(b)) => *b,
        // llama.cpp's per-pre-tokenizer defaults (llama-vocab.cpp, b11521)
        _ => {
            model == TokModel::Spm
                || matches!(
                    g.meta("tokenizer.ggml.pre").and_then(|v| v.as_str()),
                    Some(
                        "llama3"
                            | "llama-v3"
                            | "llama-bpe"
                            | "falcon3"
                            | "falcon-h1"
                            | "pixtral"
                            | "midm-2.0"
                            | "lfm2"
                            | "jina-v5-nano"
                            | "tekken"
                            | "chameleon"
                    )
                )
        }
    }
}
