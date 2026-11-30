//! Resumable token-level generation: the loop behind [`GenerativeSLM::generate_tokens_with`],
//! one step at a time, so a caller that cannot block (a browser page) can pull text as it is
//! produced and stop whenever it likes.

use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::slm::cached::{CacheParts, CachedTransformer};
use crate::slm::corpus::hex_to_char;
use crate::slm::generate::{drain_utf8, earliest_stop, held_back, Generation, StopReason};
use crate::slm::sampling::{sample_with_params, SamplingParams};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
