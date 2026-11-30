//! The Train tab's pre-flight panel: before Start, the parameter count, the
//! estimated peak RAM against the free RAM, and whether the saved model will
//! run in llama.cpp.
//!
//! Everything is computed from the form values with the engine's own functions
//! (`TransformerNet::check_size` and `estimate_train_peak_bytes` through the
//! [`crate::sizing::estimate`] module, so the numbers match the Train button's tooltip
//! and the engine's refusal). Nothing is allocated or trained.

use crate::infra::error::CmdError;
use crate::sizing::estimate::{estimate, JobKind, JobParams, Throughput};
use crate::sizing::estimate_cmd::resolve;
use crate::sizing::hardware::{self, HardwareInfo};
use crate::AppState;
use ferrum_core::TransformerNet;
use serde::Serialize;
use tauri::State;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
