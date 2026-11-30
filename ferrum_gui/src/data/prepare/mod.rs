//! The Prepare tab: `train_transformer prepare` with the same code. The files
//! are read and written by `slm_cli::prepare` in the backend (a corpus never
//! passes through the webview), so for the same options the splits and the
//! manifest are byte-identical to the CLI's. The manifest `args` are the
//! equivalent CLI flags, so a GUI run can be repeated on the command line.

use crate::infra::error::CmdError;
use crate::infra::jobs::Job;
use crate::infra::paths::{checked_dir, checked_input};
use crate::AppState;
use ferrum_core::{StopCondition, DOC_SEP};
use serde::{Deserialize, Serialize};
use slm_cli::prepare::{prepare, PrepareOptions, PrepareProgress};
use std::collections::BTreeMap;
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub(crate) use part_b::*;
pub use part_c::*;
