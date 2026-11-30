//! Int8 quantization primitives shared by GGUF serialization (post-training
//! quantization on save) and Quantization Aware Training (QAT).
//!
//! Quantization is symmetric per-tensor: `value ≈ i8 × scale` with
//! `scale = max|value| / 127`. During QAT, [`fake_quantize_int8`] snaps a
//! weight tensor onto that int8 grid in place (quantize → dequantize), so the
//! forward and backward passes see exactly the weights an int8-serialized
//! model will run with, while the optimizer keeps updating full-precision
//! master weights (straight-through estimator).

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

pub use part_a::*;
pub use part_b::*;
pub use part_d::*;
pub use part_e::*;
