//! Model files: Ferrum models are stored as GGUF (weights + metadata +
//! tokenizer in one file). Weights are dequantized to f32 in memory.
//!
//! A BPE transformer SLM is written in llama.cpp's `gpt2` layout, so
//! llama.cpp / Ollama / LM Studio run it as-is. Every other model uses the
//! generic `ferrum` layout (`ferrum.format = 1`):
//!
//! | Key / tensor | Type | Meaning |
//! |---|---|---|
//! | `general.architecture` | string | `"ferrum"` |
//! | `general.name` | string | `ModelMetadata.dataset_name` |
//! | `ferrum.format` | u32 | `1` |
//! | `ferrum.quant` | string | `"f32"`, `"int8"` or `"int4"` (matrix precision) |
//! | `ferrum.metadata` | string | `ModelMetadata::to_json()` |
//! | `ferrum.normalizer` | string | `Normalizer::encode()` (empty for SLMs) |
//! | `ferrum.layer_count` | u32 | number of layers |
//! | `ferrum.layer.{i}.type` | string | `linear`, `activation`, `flatten`, `embedding`, `layernorm`, `transformer_block` |
//! | `ferrum.layer.{i}.{dim}` | u32 | `linear`: `in`, `out`; `activation`: `kind`; `embedding`: `vocab`, `seq`, `dim`; `layernorm`: `dim`; `transformer_block`: `context`, `heads`, `dim`, `hidden` |
//! | `l{i}.{param}` | F32 / Q8_0 / Q4_0 | GGML dims `[cols, rows]` for a row-major `[rows, cols]` matrix, `[n]` for a vector; 2-D weights quantized at the requested precision when GGML ne0 % 32 == 0, otherwise F32 |
//!
//! Parameter names: `linear`: `weight` `[in,out]`, `bias`; `embedding`:
//! `token`, `pos`; `layernorm`: `gamma`, `beta`; `transformer_block`: `ln1.*`,
//! `q.*`, `k.*`, `v.*`, `out.*`, `ln2.*`, `ffn1.*`, `ffn2.*` (each
//! `weight`/`bias`, or `gamma`/`beta` for the norms).
//!
//! Quantization: matrices whose GGML row length is a multiple of 32 are
//! stored as Q8_0 / Q4_0 when requested; vectors are always F32. The pre-GGUF
//! `.bin` model format is no longer readable.

mod consistency;
mod decode;
mod encode;
mod generic;
mod gpt2;
mod info;

#[cfg(test)]
mod test_support;

pub(crate) use self::consistency::check_slm_consistency;

pub use self::decode::{from_gguf, from_gguf_vec};
pub use self::encode::to_gguf;
pub use self::info::{gguf_format, gguf_quant};

use crate::error::{InferError, Result};
use crate::gguf::{GGML_F32, GGML_Q4_0, GGML_Q8_0};
use crate::meta::{ModelMetadata, Normalizer};
use crate::model::Sequential;
use crate::quant::q8_0_eligible;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
use part_b::*;
