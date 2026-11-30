//! A tiny synthetic Llama GGUF (2 layers, dim 8, 32-token letter vocabulary, f32 weights), built
//! in memory: the stub model for the imported-model tests. Shared by the unit tests
//! (`src/test_util/mod.rs` includes this file) and the integration tests.

#![allow(dead_code, unused_imports)] // each test crate uses a different subset

use ferrum_core::{GgufBuilder, MetaValue};

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
