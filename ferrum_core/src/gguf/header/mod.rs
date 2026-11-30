//! Header and tensor-directory parsing, extent validation and offset patching.

use crate::error::{InferError, Result};
use crate::gguf::cursor::{fmt, read_value, to_usize, Cur};
use crate::gguf::format::{align_up, type_nbytes, DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::gguf::{MetaValue, TensorInfo};
use std::collections::BTreeMap;
use std::io::Read;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub(crate) use part_a::*;
pub(super) use part_b::*;
#[cfg(test)]
pub(crate) use part_c::*;
