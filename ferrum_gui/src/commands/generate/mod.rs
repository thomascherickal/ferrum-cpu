//! The Generate tab: sampling controls, stop strings, streaming and cancel.

use super::time_seed;
use crate::infra::error::CmdError;
use crate::infra::jobs::{Job, JobGuard};
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{GenerativeSLM, Rng, SamplingParams};
use serde::Deserialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
