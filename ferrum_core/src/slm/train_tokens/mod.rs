//! Training from a pre-tokenized [`TokenFile`]: windows are streamed from disk, so the corpus
//! may be larger than RAM. The result is bit-identical to training on the same ids in memory
//! (same RNG draws, same window order), serial or threaded.

use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig, ValidationProgress};
use crate::slm::corpus::LmTokens;
use crate::slm::training_loop::{prepare_net, run_training};
use crate::slm::GenerativeSLM;
use crate::token_file::TokenFile;
use crate::tokenizer::ByteBpeTokenizer;
use crate::train_transformer::Prefix;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

use part_a::*;
