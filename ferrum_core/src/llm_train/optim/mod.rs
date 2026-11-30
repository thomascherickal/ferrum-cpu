//! Optimizer step, gradient clipping and QAT weight snapshots.

use crate::llm_train::params::{param_data_mut, param_data_ref, param_meta};
use crate::llm_train::LlamaTrainer;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
