//! The metadata table and final byte layout of the synthetic llama GGUF.
use super::bytes::{kv_f32, kv_str, kv_u32, put_u32, put_u64};
use super::tbuf::TBuf;
use crate::gguf::format::{align_up, DEFAULT_ALIGNMENT, GGUF_MAGIC};

/// The 9 metadata KVs of `synth_llama_cfg`; returns the bytes and their count.
pub(super) fn llama_meta(
    arch: &str,
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    ffn: usize,
) -> (Vec<u8>, u64) {
    let mut meta = Vec::new();
    kv_str(&mut meta, "general.architecture", arch);
    kv_u32(&mut meta, &format!("{arch}.embedding_length"), dim as u32);
    kv_u32(&mut meta, &format!("{arch}.block_count"), n_layers as u32);
    kv_u32(
        &mut meta,
        &format!("{arch}.attention.head_count"),
        n_heads as u32,
    );
    kv_u32(
        &mut meta,
        &format!("{arch}.attention.head_count_kv"),
        n_heads as u32,
    );
    kv_u32(
        &mut meta,
        &format!("{arch}.feed_forward_length"),
        ffn as u32,
    );
    kv_u32(&mut meta, &format!("{arch}.context_length"), 32);
    kv_f32(
        &mut meta,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        1e-5,
    );
    kv_f32(&mut meta, &format!("{arch}.rope.freq_base"), 10000.0);
    let n_meta = 9u64;
    (meta, n_meta)
}

/// Header, metadata, tensor directory, alignment padding, then tensor data.
pub(super) fn assemble(t: &TBuf, meta: &[u8], n_meta: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, t.count as u64);
    put_u64(&mut bytes, n_meta);
    bytes.extend_from_slice(meta);
    bytes.extend_from_slice(&t.infos);
    let pad = align_up(bytes.len(), DEFAULT_ALIGNMENT as usize) - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    bytes.extend_from_slice(&t.data);
    bytes
}
