//! k-quant super-block encoders (Q4_K / Q5_K / Q6_K).

use crate::gguf::{Q4_K_BLOCK, Q5_K_BLOCK, Q6_K_BLOCK, QK_K};
use crate::gguf_write::blocks::f32_to_f16;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub(super) use part_a::*;
pub(super) use part_b::*;
pub(super) use part_c::*;
