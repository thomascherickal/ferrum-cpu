//! The generic `ferrum` architecture codec for every other model.

use crate::activation::Activation;
use crate::error::Result;
use crate::gguf::bounded;

use crate::layer::{
    ActivationLayer, Embedding, Flatten, Layer, LayerNorm, Linear, TransformerBlock,
};

use crate::loader::decode::GgufIn;
use crate::loader::encode::GgufOut;
use crate::loader::{bad, mul_dims};
use crate::meta::{ModelMetadata, Normalizer};
use crate::model::Sequential;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_b::*;
