//! GgufBuilder: metadata + tensor directory + aligned data to GGUF v3 bytes.

use crate::fs_atomic::atomic_write;

use crate::gguf::{
    MetaValue, DEFAULT_ALIGNMENT, GGUF_MAGIC, VT_ARRAY, VT_BOOL, VT_F32, VT_F64, VT_I16, VT_I32,
    VT_I64, VT_I8, VT_STRING, VT_U16, VT_U32, VT_U64, VT_U8,
};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
use part_b::*;
use part_c::*;
use part_d::*;
