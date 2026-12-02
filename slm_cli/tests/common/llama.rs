use super::llama_tensors::llama_tensors;
use ferrum_core::{GgufBuilder, MetaValue};

pub fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut o = Vec::new();
    for &x in xs {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}

/// A tiny but complete `llama`-architecture GGUF (2 layers, dim 8, all F32
/// tensors). Mirrors `tiny_llama` in `tests/tests/test_gguf_export.rs`; kept
/// as a minimal duplicate here since that helper lives in a different crate.
pub fn tiny_llama_gguf_bytes() -> Vec<u8> {
    tiny_llama_gguf_with_tokens(&(0..32).map(|i| format!("t{i}")).collect::<Vec<_>>())
}

/// Same model with a caller-supplied (32-entry) vocabulary, so a corpus can
/// actually be tokenized.
pub fn tiny_llama_gguf_with_tokens(tokens: &[String]) -> Vec<u8> {
    tiny_llama_gguf(Some(tokens), &[])
}

/// The tiny llama model with an optional vocabulary (`None`: no tokenizer metadata at all) and
/// extra metadata keys (chat template, BOS id, ...).
pub fn tiny_llama_gguf(tokens: Option<&[String]>, extra: &[(&str, MetaValue)]) -> Vec<u8> {
    tiny_llama_gguf_opts(tokens, extra, false)
}

/// The tiny llama with tied embeddings: no `output.weight`, the head reuses `token_embd.weight`.
pub fn tiny_llama_gguf_tied(tokens: &[String]) -> Vec<u8> {
    tiny_llama_gguf_opts(Some(tokens), &[], true)
}

fn tiny_llama_gguf_opts(
    tokens: Option<&[String]>,
    extra: &[(&str, MetaValue)],
    tied: bool,
) -> Vec<u8> {
    let (dim, n_layers, n_heads, ffn, vocab) = (8usize, 2usize, 2usize, 16usize, 32usize);

    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    b.meta("llama.embedding_length", MetaValue::U32(dim as u32));
    b.meta("llama.block_count", MetaValue::U32(n_layers as u32));
    b.meta("llama.attention.head_count", MetaValue::U32(n_heads as u32));
    b.meta(
        "llama.attention.head_count_kv",
        MetaValue::U32(n_heads as u32),
    );
    b.meta("llama.feed_forward_length", MetaValue::U32(ffn as u32));
    // `extra` may override the 16-token default context window.
    let ctx = extra
        .iter()
        .find(|(k, _)| *k == "llama.context_length")
        .map_or(MetaValue::U32(16), |(_, v)| v.clone());
    b.meta("llama.context_length", ctx);
    b.meta(
        "llama.attention.layer_norm_rms_epsilon",
        MetaValue::F32(1e-5),
    );
    if let Some(tokens) = tokens {
        b.meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()));
        b.meta(
            "tokenizer.ggml.tokens",
            MetaValue::Array(
                tokens
                    .iter()
                    .map(|t| MetaValue::String(t.clone()))
                    .collect(),
            ),
        );
    }
    for (k, v) in extra.iter().filter(|(k, _)| *k != "llama.context_length") {
        b.meta(k, v.clone());
    }

    llama_tensors(b, (dim, n_layers, n_heads, ffn, vocab), tied).into_bytes()
}

pub fn letter_vocab() -> Vec<String> {
    let mut v: Vec<String> = ('a'..='z').map(|c| c.to_string()).collect();
    v.push("\u{120}".into());
    v.extend((0..5).map(|i| format!("<f{i}>")));
    v
}
