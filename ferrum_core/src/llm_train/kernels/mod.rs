//! Scalar / row kernels: linear, RMSNorm, SiLU, RoPE and cross-entropy.

use crate::error::{InferError, Result};
use crate::layer::Linear;
use crate::llm::{RopeScaling, RopeType};
use crate::llm_train::buffers::LinBuf;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_a::*;
pub(super) use part_b::*;
