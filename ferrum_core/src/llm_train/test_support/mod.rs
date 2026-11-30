//! Shared fixtures for the unit tests of this module tree.

use crate::layer::Linear;
use crate::llm::{Attention, FeedForward, LlamaBlock, LlamaConfig, LlamaModel, RmsNorm, RopeType};
use crate::llm_train::params::param_data_ref;
use crate::llm_train::LlamaTrainer;
use crate::rng::Rng;

mod part_a;
mod part_b;

pub(super) use part_a::*;
pub(super) use part_b::*;
