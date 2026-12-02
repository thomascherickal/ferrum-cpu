//! Inspect saved models and run imported GGUFs (Llama/Qwen checkpoints).

use super::generate::{one_f32, parse_stops, sampling_from};
use super::gguf_stream::FragmentStream;
use super::guard::{available_memory_bytes, gguf_resident_bytes, parse_quant, ram_guard};
use super::time_seed;
use crate::infra::error::CmdError;
use crate::infra::jobs::{Job, JobGuard};
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::llm_stop::StopMatcher;
use ferrum_core::{
    ChatFormat, GenerativeSLM, Gguf, GgufTokenizer, LlamaModel, LlamaTrainer, QKind, Rng,
};
use serde::{Deserialize, Serialize};
use slm_cli::file_kind::FileKind;
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
use part_d::*;
use part_e::*;
use part_f::*;
