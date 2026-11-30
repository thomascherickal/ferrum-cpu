//! Evaluation and loglikelihood scoring against held-out text.

use crate::error::{InferError, Result};
use crate::slm::cached::CachedTransformer;
use crate::slm::sampling::argmax_first;
use crate::slm::GenerativeSLM;
use crate::tensor::Tensor;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
use part_c::*;
