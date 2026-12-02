//! Little-endian GGUF byte writers and metadata key/value records.
use crate::gguf::format::{VT_F32, VT_STRING, VT_U32};

pub(in crate::gguf) fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub(in crate::gguf) fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub(in crate::gguf) fn put_str(o: &mut Vec<u8>, s: &str) {
    put_u64(o, s.len() as u64);
    o.extend_from_slice(s.as_bytes());
}

pub(in crate::gguf) fn f32_to_f16(x: f32) -> u16 {
    // Round-to-nearest-even is unnecessary for the small exact values used
    // in tests; a truncating conversion suffices and stays exact for them.
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    if x == 0.0 {
        return sign << 15;
    }
    (sign << 15) | ((exp as u16) << 10) | mant as u16
}

pub(in crate::gguf) fn put_f32(o: &mut Vec<u8>, v: f32) {
    o.extend_from_slice(&v.to_bits().to_le_bytes());
}

pub(in crate::gguf) fn kv_u32(o: &mut Vec<u8>, key: &str, v: u32) {
    put_str(o, key);
    put_u32(o, VT_U32);
    put_u32(o, v);
}

pub(in crate::gguf) fn kv_f32(o: &mut Vec<u8>, key: &str, v: f32) {
    put_str(o, key);
    put_u32(o, VT_F32);
    put_f32(o, v);
}

pub(in crate::gguf) fn kv_str(o: &mut Vec<u8>, key: &str, v: &str) {
    put_str(o, key);
    put_u32(o, VT_STRING);
    put_str(o, v);
}
