//! The Export tab: write a loaded, optionally fine-tuned, llama/qwen2 model
//! back out as a runnable GGUF at a chosen quantisation.

use super::guard::{available_memory_bytes, gguf_resident_bytes, ram_guard};
use crate::infra::error::CmdError;
use crate::infra::jobs::Job;
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{Gguf, LlamaTrainer};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
use part_b::*;
pub(crate) use part_c::*;
