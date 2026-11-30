//! Adam step, gradient clipping and parameter / gradient views.

use crate::error::Result;
use crate::optim::Adam;
use crate::tensor::Tensor;
use crate::train_transformer::param::Param;
use crate::train_transformer::TransformerNet;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
