//! The Train tab: train a transformer SLM in-process with streamed progress.

use super::guard::parse_quant;
use super::stop::stop_condition;
use crate::infra::error::CmdError;
use crate::infra::jobs::{Job, JobGuard};
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{validate_for_training, GenerativeSLM, Rng, TransformerConfig, ValidationConfig};
use serde::{Deserialize, Serialize};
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
use part_c::*;
use part_d::*;
use part_e::*;
use part_f::*;
