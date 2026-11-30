//! Pure-`std` GGUF reader — import externally pretrained weights into Ferrum.
//!
//! GGUF (the llama.cpp model container) is the lingua franca for distributing
//! quantized LLM/SLM weights. This module parses it with **zero dependencies**
//! and **no `unsafe`**: header, the full typed metadata key/value table, the
//! tensor directory, and dequantization of the common block formats (F32, F16,
//! Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1) into f32 — from which [`crate::quant::QWeight`] packs
//! them to Ferrum's in-memory int4/int8 (Opt#1).
//!
//! There is no `mmap` (it would need `unsafe`), so [`Gguf::from_path`] reads the
//! file into memory; that is fine for the import step, where the int4 result is
//! what stays resident.
//!
//! ## Architecture gap — read this before expecting a Llama to *run*
//!
//! Importing weights ≠ running the model. Ferrum's [`crate::layer::TransformerBlock`]
//! is a **learned-positional-embedding + LayerNorm + ReLU-FFN** decoder. Modern
//! GGUF models (Llama/Qwen/Mistral/Phi) use **RoPE** positions, **RMSNorm**,
//! **SwiGLU** gated FFNs, and often **grouped-query attention** — none of which
//! this block implements. So this reader will faithfully import the *tensors* of
//! such a model, but running it end-to-end additionally requires a matching
//! block (RoPE + RMSNorm + SwiGLU + GQA). `Gguf::into_ferrum_slm` therefore
//! converts only models whose GGUF `*.architecture` Ferrum can actually execute,
//! and returns a clear error otherwise rather than producing wrong output.

mod cursor;
mod dequant;
mod format;
mod header;
mod llama;
mod num_array;
mod tensors;

#[cfg(test)]
mod test_support;

pub use self::dequant::f16_to_f32;

#[cfg(test)]
pub(crate) use self::dequant::get_scale_min_k4;

pub(crate) use self::format::{
    DEFAULT_ALIGNMENT, GGML_F16, GGML_F32, GGML_I16, GGML_I32, GGML_Q4_0, GGML_Q4_1, GGML_Q4_K,
    GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_Q8_1, GGUF_MAGIC, Q4_K_BLOCK, Q5_K_BLOCK, Q6_K_BLOCK, QK,
    QK_K, VT_ARRAY, VT_BOOL, VT_F32, VT_F64, VT_I16, VT_I32, VT_I64, VT_I8, VT_STRING, VT_U16,
    VT_U32, VT_U64, VT_U8,
};

pub(crate) use self::header::bounded;

#[cfg(test)]
pub(crate) use self::header::patch_tensor_offset;

pub(crate) use self::llama::transpose_2d;

pub use self::num_array::NumArray;

use crate::error::Result;
use crate::gguf::cursor::{fmt, to_usize};
use crate::gguf::header::{check_extents, is_truncation, parse_header, read_fully};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::sync::Mutex;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
