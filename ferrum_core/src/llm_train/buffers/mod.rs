//! Flat gradient / moment buffers mirroring the Llama parameter layout.

use crate::layer::Linear;
use crate::llm::LlamaModel;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub(super) use part_a::*;
