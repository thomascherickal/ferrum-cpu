//! Requested output precision (`GgufQuant`), size labels and per-tensor type planning.

use crate::gguf::{
    GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q4_1, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    GGML_Q8_1, QK, QK_K,
};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
