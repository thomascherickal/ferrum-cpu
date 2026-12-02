//! `train` (and the train-or-load step `run` shares): corpus -> trained GGUF model.

use crate::args::*;
use crate::util::*;
use crate::validate::*;
use ferrum_core::{ByteBpeTokenizer, GenerativeSLM, Rng, TokenFile, ValidationConfig};
use std::time::Instant;

mod banner;
mod checks;
mod cmd;
mod dispatch;
mod finish;
mod fit;
mod input;
mod sample;
mod save;

use banner::print_banner;
use checks::checked_config;
use dispatch::dispatch;
use finish::finish;
use fit::fit;

pub(crate) use cmd::cmd_train;
pub(crate) use input::{should_stream_text_corpus, stream_threshold, Input};
pub(crate) use sample::{print_sample, print_sample_from};
pub(crate) use save::{train_and_save, train_and_save_input};

#[cfg(test)]
mod tests;
