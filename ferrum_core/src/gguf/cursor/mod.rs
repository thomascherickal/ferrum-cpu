//! Bounds-checked little-endian cursor and metadata value decoding.

use crate::error::{InferError, Result};

use crate::gguf::format::{
    VT_ARRAY, VT_BOOL, VT_F32, VT_F64, VT_I16, VT_I32, VT_I64, VT_I8, VT_STRING, VT_U16, VT_U32,
    VT_U64, VT_U8,
};

use crate::gguf::{MetaValue, NumArray};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(super) use part_a::*;
pub(super) use part_b::*;
