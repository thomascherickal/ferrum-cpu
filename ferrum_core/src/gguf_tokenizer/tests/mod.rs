use super::*;
use crate::chat_format::{encode_segments, Segment};

// ── In-memory GGUF builders (reuse the writer pattern from gguf.rs tests) ──
fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

fn put_str(o: &mut Vec<u8>, s: &str) {
    put_u64(o, s.len() as u64);
    o.extend_from_slice(s.as_bytes());
}

fn kv_str(o: &mut Vec<u8>, key: &str, v: &str) {
    put_str(o, key);
    put_u32(o, 8); // VT_STRING
    put_str(o, v);
}

fn kv_u32(o: &mut Vec<u8>, key: &str, v: u32) {
    put_str(o, key);
    put_u32(o, 4); // VT_U32
    put_u32(o, v);
}

fn kv_bool(o: &mut Vec<u8>, key: &str, v: bool) {
    put_str(o, key);
    put_u32(o, 7); // VT_BOOL
    o.push(v as u8);
}

fn kv_str_array(o: &mut Vec<u8>, key: &str, items: &[&str]) {
    put_str(o, key);
    put_u32(o, 9); // VT_ARRAY
    put_u32(o, 8); // elem type STRING
    put_u64(o, items.len() as u64);
    for s in items {
        put_str(o, s);
    }
}

/// A GGUF carrying only a tokenizer metadata table (no tensors).
fn tok_gguf(kvs: &[u8], n_kv: u64) -> Gguf {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, 0x4655_4747); // GGUF magic
    put_u32(&mut bytes, 3); // version
    put_u64(&mut bytes, 0); // tensor_count
    put_u64(&mut bytes, n_kv);
    bytes.extend_from_slice(kvs);
    // Pad to alignment 32 so the (empty) data section is in-bounds.
    let pad = bytes.len().div_ceil(32) * 32 - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    Gguf::parse(bytes).unwrap()
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
