//! GGUF / GGML format constants and on-disk size arithmetic.

use crate::error::Result;
use crate::gguf::cursor::fmt;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
pub(super) use part_b::*;
