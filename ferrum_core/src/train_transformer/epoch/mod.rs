//! Serial training epochs and step-budget training.

use crate::error::{InferError, Result};
use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::source::TokenSource;

#[cfg(not(target_arch = "wasm32"))]
use crate::train_transformer::threaded::epoch_sharded;

use crate::train_transformer::TransformerNet;
use crate::verbose;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub use part_b::*;
use part_c::*;
