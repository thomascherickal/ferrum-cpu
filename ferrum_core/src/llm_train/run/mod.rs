//! What a fine-tune run records in its `.flck` and checks on `--resume`: the corpus id, the
//! batch and window it trains with, its learning-rate settings, and where its current epoch
//! began, so a resume from the middle of an epoch replays the rest of its window order.
//! Every key is optional; a checkpoint without them loads and resumes as before.

use crate::ckpt;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gguf_write::GgufBuilder;
use crate::llm_train::LlamaTrainer;
use crate::resume::{check_corpus, read_one, refuse_changed, EpochStart, RunSettings};
use crate::rng::Rng;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
