//! The Evaluate tab: score a model on held-out text, with the numbers of
//! `train_transformer eval --json` (perplexity, cross-entropy, bits per token,
//! bits per byte, tokens, bytes, seconds).
//!
//! A Ferrum model is scored with `GenerativeSLM::evaluate`; an imported
//! Llama/Qwen GGUF with `LlamaModel::score_rolling`, the same calls `eval` and
//! `eval-gguf` make. (`slm_cli`'s report formatting lives in that binary
//! crate, so the JSON is built here with the same keys.)

use crate::commands::{
    available_memory_bytes, file_name, gguf_resident_bytes, parse_quant, ram_guard,
};

use crate::infra::error::CmdError;
use crate::infra::jobs::Job;
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{apply_checkpoint_weights, GenerativeSLM, Gguf, GgufTokenizer};
use serde::{Deserialize, Serialize};
use tauri::State;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub(crate) use part_b::*;
use part_c::*;
pub use part_d::*;
