//! Fully-connected layer `y = xW + b` with optional int8 / int4 quantized weights.

use crate::error::{InferError, Result};
use crate::layer::Layer;
use crate::quant::{QKind, QWeight};
use crate::tensor::Tensor;
use crate::{ops, verbose};
use std::any::Any;
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
