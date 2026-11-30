//! Shared GGUF plumbing for the two training-checkpoint codecs
//! ([`TransformerNet::save_checkpoint`](crate::train_transformer::TransformerNet::save_checkpoint)
//! and [`LlamaTrainer::save_checkpoint`](crate::llm_train::LlamaTrainer::save_checkpoint)).
//!
//! A checkpoint is a GGUF v3 container: `general.architecture` names the
//! codec, `ferrum.ckpt.*` scalars carry the shape / flags / step / RNG state,
//! and every parameter contributes three F32 tensors (`p{i}.data`, `p{i}.m`,
//! `p{i}.v`). Tensors are always F32: training state must be exact, never
//! quantized.

use crate::error::{InferError, Result};
use crate::gguf::{Gguf, MetaValue, NumArray, TensorInfo, GGML_F32};
use crate::gguf_write::GgufBuilder;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
pub(crate) use part_b::*;
