//! Hardware facts for the GUI: CPU, RAM and (best effort) GPUs.
//!
//! The Tauri command [`hardware_info`] feeds the "Your hardware" line and the
//! time/RAM estimates in [`crate::sizing::estimate`]. CPU and RAM come from `sysinfo`
//! (already a dependency, and cross-platform), so there is nothing to
//! cfg-gate: where a value is unavailable it is `None`.
//!
//! GPUs are detected without any new dependency: `nvidia-smi` when it can be
//! spawned (2 s timeout), and `/sys/class/drm/card*/device/*` plus the AMD KFD
//! topology when readable (Linux only; elsewhere the directories do not exist
//! and the list stays empty). **Ferrum is CPU-only**: every GPU is reported
//! with `used_by_ferrum = false` and the UI says "detected, not used by Ferrum".
//!
//! Every parser is a pure function over text so it is tested with fixtures.

use crate::infra::error::CmdError;
use serde::Serialize;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
