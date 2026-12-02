//! The Fine-tune tab: AdamW-fine-tune an imported GGUF into a `.flck` checkpoint.

use super::guard::{available_memory_bytes, gguf_resident_bytes, ram_guard};
use super::stop::stop_condition;
use super::time_seed;
use crate::infra::error::CmdError;
use crate::infra::jobs::{Job, JobGuard};
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{
    Adam, FinetuneRun, Gguf, GgufTokenizer, LlamaModel, LlamaTrainer, LrSchedule, Rng,
    SamplingParams, StopCause, StopCondition,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

pub use part_a::*;
use part_b::*;
use part_c::*;
use part_d::*;
use part_e::*;
