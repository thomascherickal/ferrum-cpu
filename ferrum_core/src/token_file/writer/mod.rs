//! One-pass atomic writer of a `ferrum-tokens` file.

use super::{element_type, TokenFileMeta, TokenFileStats, TENSOR, TOKEN_FILE_ARCH, VERSION};
use crate::error::{InferError, Result};
use crate::fs_atomic::atomic_write_with;
use crate::gguf::{MetaValue, GGML_I32};
use crate::gguf_write::GgufBuilder;
use std::io::{BufWriter, Seek, SeekFrom, Write};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
