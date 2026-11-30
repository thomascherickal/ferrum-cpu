//! Per-block forward / backward for attention and the SwiGLU feed-forward.

use crate::llm::{Attention, FeedForward, LlamaBlock, LlamaConfig};
use crate::llm_train::buffers::BlockBuf;

use crate::llm_train::kernels::{
    lin_backward, lin_forward, rmsnorm_backward_row, rope_apply, silu, silu_grad,
};

use crate::rng::Rng;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

pub(super) use part_a::*;
pub(super) use part_b::*;
use part_c::*;
pub(super) use part_d::*;
pub(super) use part_e::*;
