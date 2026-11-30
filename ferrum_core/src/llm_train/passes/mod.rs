//! Whole-model training forward and backward passes.

use crate::error::{InferError, Result};
use crate::llm::LlamaModel;

use crate::llm_train::blocks::{
    attn_forward, attn_output, block_backward, ffn_forward, ffn_output, BlockCache, FwdCache,
};

use crate::llm_train::buffers::{Buffers, LinBuf};

use crate::llm_train::kernels::{
    check_loss_finite, cross_entropy, lin_backward, lin_forward, rmsnorm_backward_row,
    rmsnorm_forward_row,
};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_a::*;
pub(super) use part_b::*;
