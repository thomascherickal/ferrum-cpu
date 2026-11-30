//! Forward / backward numeric kernels: linear, LayerNorm and causal multi-head attention.

use crate::error::Result;
use crate::layer::{matmul_naive_helper, matmul_transpose_b_helper};
use crate::ops;
use crate::tensor::Tensor;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub(super) use part_a::*;
use part_b::*;
pub(super) use part_c::*;
pub(super) use part_d::*;
mod part_e;
pub(super) use part_e::*;
