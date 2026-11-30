//! Size limits and memory estimates that guard allocation from untrusted dimensions.

use crate::error::{InferError, Result};
use crate::train_transformer::TransformerNet;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
