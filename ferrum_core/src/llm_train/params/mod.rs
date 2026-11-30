//! Parameter enumeration: f32 requirement, shapes and data views.

use crate::error::{InferError, Result};
use crate::layer::Linear;
use crate::llm::LlamaModel;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_a::*;
pub(super) use part_b::*;
