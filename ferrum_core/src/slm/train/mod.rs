//! Training entry points that build a GenerativeSLM from a corpus.

use crate::error::{InferError, Result};
use crate::meta::{ModelMetadata, Normalizer, TaskType};
use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig, ValidationProgress};
use crate::slm::corpus::{tokenize_for_lm_cfg, LmTokens};
use crate::slm::scoring::Evaluation;
use crate::slm::training_loop::{prepare_net, run_training};
use crate::slm::{GenerativeSLM, TokenizerCache};
use crate::train_transformer::{TokenSource, TransformerNet};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

use part_e::*;
mod part_f;
