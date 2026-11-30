//! f16 conversion and the f32 / f16 / legacy Q4 / Q8 block encoders.

use crate::error::{InferError, Result};

use crate::gguf::{
    GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q4_1, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    GGML_Q8_1, QK, QK_K,
};

use crate::gguf_write::kquant::{enc_q4_k, enc_q5_k, enc_q6_k};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub(crate) use part_b::*;
use part_c::*;
