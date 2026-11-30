//! Per-format dequantizers (f16, legacy Q4/Q5/Q8, k-quants).

use crate::error::Result;
use crate::gguf::cursor::{fmt, Cur};
use crate::gguf::format::{Q2_K_BLOCK, Q3_K_BLOCK, QK, QK_K};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub(crate) use part_b::*;
pub(super) use part_c::*;
pub(super) use part_d::*;
