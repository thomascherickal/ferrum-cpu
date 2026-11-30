//! Shared fixtures for the unit tests of this module tree.

use crate::meta::{ModelMetadata, Normalizer, TaskType};
use crate::model::Sequential;
use crate::rng::Rng;
use crate::slm::cached::FEEDS;
use crate::slm::config::TransformerConfig;
use crate::slm::corpus::{char_to_hex, tokenize_for_lm_cfg};
use crate::slm::sampling::SamplingParams;
use crate::slm::training_loop::{prepare_net, run_training};
use crate::slm::GenerativeSLM;
use crate::tensor::Tensor;
use crate::tokenizer::ByteBpeTokenizer;
use crate::train_transformer::TransformerNet;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

mod part_a;
mod part_b;
mod part_c;

pub(super) use part_a::*;
pub(super) use part_b::*;
pub(super) use part_c::*;
