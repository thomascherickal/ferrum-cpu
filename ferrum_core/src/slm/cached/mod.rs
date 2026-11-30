//! KV-cached incremental forward driver for models with transformer blocks.

use crate::error::{InferError, Result};
use crate::layer::{Embedding, KvCache, TransformerBlock};
use crate::model::Sequential;
use crate::tensor::Tensor;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_a::*;
