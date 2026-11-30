//! Corpus tokenization for language-model training (char-level and BPE).

use crate::error::{InferError, Result};
use crate::slm::config::TransformerConfig;
use crate::tokenizer::ByteBpeTokenizer;
use std::collections::HashSet;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
