//! GGUF checkpoint save / load with strict header validation.

use crate::ckpt;
use crate::error::{InferError, Result};

pub(crate) use crate::resume::{EpochStart, RunSettings};

use crate::rng::Rng;
use crate::train_transformer::TransformerNet;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
