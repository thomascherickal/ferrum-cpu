//! Tensor access: raw bytes, f32 dequantization and quantized-weight import.

use crate::error::Result;
use crate::gguf::cursor::{fmt, to_usize};

use crate::gguf::dequant::{
    dequant_q2_k, dequant_q3_k, dequant_q4_0, dequant_q4_1, dequant_q4_k, dequant_q5, dequant_q5_k,
    dequant_q6_k, dequant_q8_0, dequant_q8_1, f16_to_f32,
};

use crate::gguf::format::{
    type_nbytes, GGML_F16, GGML_F32, GGML_Q2_K, GGML_Q3_K, GGML_Q4_0, GGML_Q4_1, GGML_Q4_K,
    GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_Q8_1,
};

use crate::gguf::{Gguf, Source, TensorInfo};
use crate::quant::{QKind, QWeight};
use std::borrow::Cow;
use std::io::SeekFrom;
use std::io::{Read, Seek};

#[cfg(test)]
mod tests;

mod part_a;
