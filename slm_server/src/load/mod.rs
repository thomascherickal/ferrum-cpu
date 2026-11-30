//! Opening a model file: tell Ferrum's own models from imported Llama/Qwen GGUFs by
//! `general.architecture`, refuse what cannot be served, and run the RAM guard before an
//! imported model's weights are read.

use crate::backend::Backend;
use crate::imported::Imported;
use crate::info::{info_for, info_for_imported, Info};
use ferrum_core::memory::{memory_error, resident_bytes};
use ferrum_core::{GenerativeSLM, Gguf, GgufTokenizer, QKind};
use sha2::{Digest, Sha256};
use std::io::Read;

#[cfg(test)]
mod tests;

mod part_a;

pub(crate) use part_a::*;
