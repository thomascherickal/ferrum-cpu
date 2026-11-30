//! Streaming reader of a `ferrum-tokens` file.

use super::{element_type, TENSOR, TOKEN_FILE_ARCH, VERSION};
use crate::error::{InferError, Result};
use crate::gguf::{Gguf, MetaValue};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
