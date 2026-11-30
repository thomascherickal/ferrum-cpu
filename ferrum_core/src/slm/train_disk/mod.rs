//! Disk-streamed BPE training for text corpora of any size.
//!
//! Instead of loading the entire text file into a `String` in RAM, [`stream_text_to_token_file`]
//! and [`GenerativeSLM::train_transformer_from_path`] stream the corpus from disk in two bounded-
//! memory passes:
//! 1. Learn (or reuse from `cfg.tokenizer_path`) a [`ByteBpeTokenizer`] via
//!    [`ByteBpeTokenizer::train_from_file`].
//! 2. Stream-encode the text file through a [`BufReader`] into a `ferrum-tokens` [`TokenFile`] on
//!    disk, then train over its windows via [`GenerativeSLM::train_transformer_tokens`].

use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig, ValidationProgress};
use crate::slm::GenerativeSLM;
use crate::token_file::{write_token_file, TokenFile, TokenFileMeta};
use crate::tokenizer::{ByteBpeTokenizer, DOC_SEP};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
