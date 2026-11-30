//! The llama.cpp-compatible gpt2 codec used for BPE transformer SLMs.

use crate::activation::Activation;
use crate::error::Result;
use crate::gguf::{transpose_2d, MetaValue, NumArray};
use crate::layer::{ActivationLayer, Embedding, LayerNorm, Linear, TransformerBlock};
use crate::loader::decode::GgufIn;
use crate::loader::encode::GgufOut;
use crate::loader::{bad, mul_dims, LN_EPS};
use crate::meta::{ModelMetadata, Normalizer, TaskType};
use crate::model::Sequential;
use crate::tokenizer::{byte_to_unicode, ByteBpeTokenizer};
use std::collections::HashMap;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub(super) use part_a::*;
use part_c::*;
pub(super) use part_d::*;
