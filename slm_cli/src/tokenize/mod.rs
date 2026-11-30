//! `tokenize`: a corpus of any size -> a `ferrum-tokens` GGUF that `train` streams from disk.
//!
//! [`tokenize`] is the whole command without argument parsing or printing; the `tokenize`
//! subcommand and the GUI both call it, so they write the same ids.

use crate::hash::sha256_hex;
use crate::outputs::{check_distinct_paths, check_writable};
use crate::prepare::{expand_inputs, for_each_raw_doc};
use ferrum_core::{write_token_file, ByteBpeTokenizer, InferError, StopCondition, TokenFileMeta};
use sha2::Sha256;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
use part_b::*;
pub use part_c::*;
