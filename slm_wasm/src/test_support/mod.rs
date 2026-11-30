//! Tiny trained models shared by the unit tests (the bytes the browser would fetch).

use ferrum_core::model::Sequential;

use ferrum_core::{
    to_bytes, Embedding, GenerativeSLM, LayerNorm, Linear, ModelMetadata, Normalizer, Rng,
    TaskType, TransformerBlock, TransformerConfig,
};

use std::sync::OnceLock;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
