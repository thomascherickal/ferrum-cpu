//! Primitive math kernels. All raw arithmetic lives here — nothing above
//! this module does floating-point arithmetic directly.

use crate::error::{InferError, Result};
use crate::quant::{QKind, QWeight};
use crate::tensor::Tensor;
use crate::verbose;
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;

use part_a::*;
use part_b::*;
pub use part_c::*;
use part_d::*;
pub use part_e::*;
pub use part_f::*;
pub use part_g::*;
