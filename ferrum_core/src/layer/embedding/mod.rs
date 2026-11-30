//! Token + learned positional embedding lookup.

use crate::error::{InferError, Result};
use crate::layer::Layer;
use crate::tensor::Tensor;
use crate::verbose;
use std::any::Any;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
