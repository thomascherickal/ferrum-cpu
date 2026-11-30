//! The `estimate_job` command: resolves file sizes and model facts, reads the
//! live hardware, and calls the pure [`crate::sizing::estimate::estimate`].

use crate::infra::error::CmdError;
use crate::infra::paths::{checked_input, checked_path};

use crate::sizing::estimate::{
    estimate, Estimate, GgufFacts, JobKind, JobParams, SlmFacts, Throughput,
};

use crate::sizing::hardware;
use crate::AppState;
use ferrum_core::Gguf;
use tauri::State;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
