//! Byte, error and filler helpers, and the reader round-trip oracle.
use crate::gguf_write::blocks::encode_tensor;
use crate::gguf_write::builder::GgufBuilder;

// Test-only helper: little-endian f32 bytes.
pub(in crate::gguf_write) fn f32s_to_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}

// Round-trip a tensor through the real writer+reader stack and return the
// reconstructed f32 values. This is the encoder correctness oracle.
pub(crate) fn dequant_via_reader(data: &[f32], ggml_type: u32, dims: &[u64]) -> Vec<f32> {
    use crate::gguf::{Gguf, MetaValue};
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    b.tensor(
        "t",
        dims,
        ggml_type,
        encode_tensor(data, ggml_type).unwrap(),
    );
    let g = Gguf::parse(b.into_bytes()).unwrap();
    g.dequantize(g.tensor("t").unwrap()).unwrap()
}

pub(in crate::gguf_write) fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

// Deterministic filler in [-0.1, 0.1], shared by fixture builders below and
// by tests that need to know a fixture tensor's exact source values.
pub(in crate::gguf_write) fn det_fill(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((seed * 131 + i * 17) % 101) as f32 / 500.0) - 0.1)
        .collect()
}
