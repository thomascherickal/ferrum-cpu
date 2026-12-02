//! Hardware-aware time and RAM estimates for every GUI action that does work.
//!
//! [`estimate`] is a pure function: job kind + numbers in, [`Estimate`] out. It
//! never touches the disk or the machine (the caller resolves file sizes and
//! model facts, see `estimate_cmd`), so it is unit-tested with plain numbers.
//!
//! **Everything here is an estimate.** The rates are *measured* on one reference
//! machine (11th Gen Intel Core i5-1135G7, 4 cores / 8 threads, 15 GiB, release
//! build, 2026-10-26; sources in the constants' comments) and carried to other
//! machines in two ways: with a live benchmark from the Capable tab
//! ([`Throughput`]) the rates are scaled by how much faster or slower this CPU
//! is; without one they are used as they are ("a 2021 mobile quad-core"), which
//! is conservative for a modern desktop. Thread scaling is interpolated from
//! the measured 1/2/4/8-thread points and assumed flat beyond 8 threads
//! (unmeasured). GPUs are **never** used by Ferrum and never enter a formula.

use crate::sizing::hardware::HardwareInfo;
use ferrum_core::TransformerNet;
use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
mod part_h;
mod part_i;
mod part_j;
mod part_k;
mod part_l;
mod part_m;

pub use part_a::*;
use part_b::*;
pub use part_c::*;
pub use part_d::*;
pub use part_e::*;
pub use part_f::*;
pub use part_g::*;
use part_h::*;
use part_i::*;
use part_j::*;
use part_k::*;
use part_l::*;
use part_m::*;
