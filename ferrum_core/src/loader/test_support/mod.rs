//! Shared fixtures for the unit tests of this module tree.

use crate::activation::Activation;
use crate::error::Result;
use crate::gguf::{Gguf, MetaValue, GGML_F32};
use crate::gguf_write::{encode_tensor, GgufBuilder};
use crate::layer::{ActivationLayer, Embedding, LayerNorm, Linear, TransformerBlock};
use crate::loader::decode::from_gguf;
use crate::meta::{ModelMetadata, Normalizer, TaskType};
use crate::model::Sequential;
use crate::slm::{GenerativeSLM, TransformerConfig};
use crate::tensor::Tensor;
use crate::tokenizer::ByteBpeTokenizer;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub(super) use part_a::*;
pub(super) use part_b::*;
pub(super) use part_c::*;
pub(super) use part_d::*;
mod part_e;
pub(super) use part_e::*;
