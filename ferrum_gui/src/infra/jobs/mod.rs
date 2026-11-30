//! Job control: one running slot per kind of long job, each with a cancel flag.
//!
//! A command takes its slot with [`Jobs::start`] before it spawns the blocking
//! task, so a second start of the same kind fails at once with a clear message.
//! The returned [`JobGuard`] frees the slot when the task ends (also on error or
//! panic) and carries the [`StopCondition`] that the engine polls once per
//! optimizer step. `cancel_job` sets the flag behind it.

use crate::infra::error::CmdError;
use crate::AppState;
use ferrum_core::StopCondition;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tauri::State;

#[cfg(test)]
mod tests;

mod part_a;

pub use part_a::*;
