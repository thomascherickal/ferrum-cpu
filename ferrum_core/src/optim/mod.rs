//! SGD with optional momentum. Stateless — each trainable layer owns its
//! own velocity buffers and calls `step` once per parameter tensor.

use crate::error::{InferError, Result};
use crate::tensor::Tensor;
use crate::verbose;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
