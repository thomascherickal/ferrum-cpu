//! One trainable transformer block and its gradient / activation records.

use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::train_transformer::param::Param;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub(super) use part_a::*;
pub(super) use part_c::*;
