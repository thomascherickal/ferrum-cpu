//! Machine-capability estimator: micro-benchmarks the host and derives
//! parameter ranges for four capabilities — load (fits in RAM), train (<24h),
//! fine-tune (<24h), and inference (>=3 tok/s) — plus a 24h eval bound.
//! Design specs (archived in ../Ferrum-Junk/docs-archive/docs/superpowers/specs/):
//! 2026-06-23-capable-module-design.md and 2026-07-02-capable-ranges-design.md.

use crate::infra::error::CmdError;
use crate::AppState;
use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;
use tauri::State;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
pub use part_d::*;
use part_e::*;
