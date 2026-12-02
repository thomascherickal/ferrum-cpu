//! A small GGUF with one F32, one Q8_0 and one Q4_0 tensor.
use super::bytes::{f32_to_f16, put_str, put_u32, put_u64};
use crate::gguf::format::{
    align_up, DEFAULT_ALIGNMENT, GGML_F32, GGML_Q4_0, GGML_Q8_0, GGUF_MAGIC, QK, VT_STRING,
};

/// Build a GGUF with one metadata string, one F32, one Q8_0, and one Q4_0
/// tensor. Returns the bytes plus the exact f32 values each tensor encodes.
pub(in crate::gguf) fn synth_gguf() -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut header = Vec::new();
    put_u32(&mut header, GGUF_MAGIC);
    put_u32(&mut header, 3); // version
    put_u64(&mut header, 3); // tensor_count
    put_u64(&mut header, 1); // kv_count

    // metadata: general.architecture = "ferrum-test"
    put_str(&mut header, "general.architecture");
    put_u32(&mut header, VT_STRING);
    put_str(&mut header, "ferrum-test");

    // Tensor data we will encode.
    let f32_vals: Vec<f32> = (0..QK as i32).map(|i| (i - 16) as f32 * 0.25).collect();
    // Q8_0: exact multiples of d.
    let q8_d = 0.5f32;
    let q8_vals: Vec<f32> = (0..QK as i32).map(|i| q8_d * (i - 16) as f32).collect();
    // Q4_0: d * (nibble-8), nibble 0..15 → value in [-8,7]·d.
    let q4_d = 0.25f32;
    let q4_vals: Vec<f32> = (0..QK as i32)
        .map(|i| q4_d * ((i % 15) - 8) as f32)
        .collect();

    let mut data = Vec::new();
    // F32 tensor.
    let off_f32 = data.len() as u64;
    for &v in &f32_vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    // Q8_0 tensor: f16 d, then 32 i8.
    let off_q8 = data.len() as u64;
    data.extend_from_slice(&f32_to_f16(q8_d).to_le_bytes());
    for i in 0..QK as i32 {
        data.push(((i - 16) as i8) as u8);
    }
    // Q4_0 tensor: f16 d, then 16 packed bytes (low→j, high→j+16).
    let off_q4 = data.len() as u64;
    data.extend_from_slice(&f32_to_f16(q4_d).to_le_bytes());
    for j in 0..(QK / 2) {
        // Stored nibble = decoded_value + 8; here decoded_value = (idx%15) - 8,
        // so the nibble is simply idx % 15.
        let lo = (j as i32 % 15) as u8 & 0x0F;
        let hi = ((j + QK / 2) as i32 % 15) as u8 & 0x0F;
        data.push((hi << 4) | lo);
    }

    // Tensor directory.
    let mut dir = Vec::new();
    for (name, ty, off) in [
        ("t_f32", GGML_F32, off_f32),
        ("t_q8", GGML_Q8_0, off_q8),
        ("t_q4", GGML_Q4_0, off_q4),
    ] {
        put_str(&mut dir, name);
        put_u32(&mut dir, 1); // n_dims
        put_u64(&mut dir, QK as u64); // dims[0]
        put_u32(&mut dir, ty);
        put_u64(&mut dir, off);
    }

    let mut bytes = header;
    bytes.extend_from_slice(&dir);
    // Pad to default alignment (32) before the data section.
    let pad = align_up(bytes.len(), DEFAULT_ALIGNMENT as usize) - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    bytes.extend_from_slice(&data);

    // Recompute q4 expected values to match the writer's nibble layout.
    let mut q4_expected = vec![0.0f32; QK];
    for j in 0..(QK / 2) {
        q4_expected[j] = q4_d * ((j as i32 % 15) - 8) as f32;
        q4_expected[j + QK / 2] = q4_d * (((j + QK / 2) as i32 % 15) - 8) as f32;
    }
    let _ = (&q8_vals, &q4_vals);
    (bytes, f32_vals, q8_vals, q4_expected)
}
