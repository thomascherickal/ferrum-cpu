//! The tiny `llama` GGUF fixture: metadata, tokenizer block and tensors.
use super::bytes::{det_fill, f32s_to_le_bytes};
use super::tiny_layer::add_tiny_layer;
use crate::gguf::{MetaValue, GGML_F32};
use crate::gguf_write::builder::GgufBuilder;

// Build a minimal but valid `llama` GGUF (2 layers, dim 8) as bytes, with all
// tensors F32 and a small gpt2 tokenizer block. Deterministic weights.
pub(in crate::gguf_write) fn tiny_llama_gguf_bytes() -> Vec<u8> {
    tiny_llama_gguf_bytes_ex(false)
}

// Same fixture as `tiny_llama_gguf_bytes`, but when `with_qkv_bias` is true
// also emits deterministic F32 `blk.{i}.attn_{q,k,v}.bias` tensors (used by
// `write_llama_gguf_roundtrips_qkv_biases` to exercise the bias-emission
// path, which the plain fixture never touches).
pub(in crate::gguf_write) fn tiny_llama_gguf_bytes_ex(with_qkv_bias: bool) -> Vec<u8> {
    build_tiny_llama(8, 2, with_qkv_bias)
}

// Generalized fixture builder. `dim` also sets `ffn = 2·dim`; a `dim` that
// is a multiple of 256 makes every projection k-quantizable end-to-end
// (used by `write_llama_gguf_emits_kquant_at_dim_256`).
pub(in crate::gguf_write) fn build_tiny_llama(
    dim: usize,
    n_layers: usize,
    with_qkv_bias: bool,
) -> Vec<u8> {
    let (n_heads, ffn, vocab, ctx) = (2usize, 2 * dim, 32usize, 16usize);
    let head_dim = dim / n_heads;

    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    b.meta("general.name", MetaValue::String("tiny".into()));
    b.meta("llama.embedding_length", MetaValue::U32(dim as u32));
    b.meta("llama.block_count", MetaValue::U32(n_layers as u32));
    b.meta("llama.attention.head_count", MetaValue::U32(n_heads as u32));
    b.meta(
        "llama.attention.head_count_kv",
        MetaValue::U32(n_heads as u32),
    );
    b.meta("llama.feed_forward_length", MetaValue::U32(ffn as u32));
    b.meta("llama.context_length", MetaValue::U32(ctx as u32));
    b.meta(
        "llama.attention.layer_norm_rms_epsilon",
        MetaValue::F32(1e-5),
    );
    // Minimal gpt2 tokenizer block (metadata only — round-trip target).
    let toks: Vec<MetaValue> = (0..vocab)
        .map(|i| MetaValue::String(format!("t{i}")))
        .collect();
    b.meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()));
    b.meta("tokenizer.ggml.tokens", MetaValue::Array(toks));

    // token_embd: dims [dim, vocab], data row-major [vocab, dim].
    f32t(&mut b, "token_embd.weight", &[dim as u64, vocab as u64], 1);
    for i in 0..n_layers {
        add_tiny_layer(&mut b, i, dim, head_dim, n_heads, ffn, with_qkv_bias);
    }
    f32t(&mut b, "output_norm.weight", &[dim as u64], 200);
    f32t(&mut b, "output.weight", &[dim as u64, vocab as u64], 201);
    b.into_bytes()
}

/// An F32 tensor of `dims` filled by `det_fill(seed, ..)`.
pub(super) fn f32t(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: usize) {
    let n: usize = dims.iter().product::<u64>() as usize;
    b.tensor(name, dims, GGML_F32, f32s_to_le_bytes(&det_fill(seed, n)));
}
