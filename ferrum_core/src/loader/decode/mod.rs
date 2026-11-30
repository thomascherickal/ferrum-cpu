//! Reading: typed GGUF accessors and the GGUF-to-model entry points.

use crate::error::Result;
use crate::gguf::{transpose_2d, Gguf, MetaValue};
use crate::layer::{LayerNorm, Linear};
use crate::loader::bad;
use crate::loader::generic::generic_from;
use crate::loader::gpt2::gpt2_from;
use crate::meta::{ModelMetadata, Normalizer};
use crate::model::Sequential;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
