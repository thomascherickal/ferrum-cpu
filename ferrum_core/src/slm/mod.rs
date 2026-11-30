//! Generic offline Edge Generative SLM Library Engine.

mod cached;
mod config;
mod corpus;
mod generate;
mod memory;
mod metrics_log;
mod persist;
mod sampling;
mod scoring;
mod stream;

#[cfg(test)]
mod test_support;

mod token_stream;
mod train;
mod train_disk;
mod train_tokens;
mod training_loop;

pub use self::config::{TransformerConfig, ValidationConfig, ValidationProgress};
pub use self::corpus::{char_to_hex, corpus_vocab, hex_to_char, tokenize_corpus};
pub use self::generate::{Generation, StopReason};
pub use self::sampling::SamplingParams;

pub(crate) use self::sampling::{argmax_first, sample_with_params};

pub use self::scoring::{Evaluation, Score};
pub use self::token_stream::GenStream;
pub use self::train_disk::{stream_text_to_token_file, STREAM_CORPUS_THRESHOLD};

use crate::error::{InferError, Result};
use crate::meta::{ModelMetadata, Normalizer, TaskType};
use crate::model::Sequential;
use crate::tokenizer::ByteBpeTokenizer;
use std::sync::{Arc, Mutex};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
