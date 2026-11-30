//! Public generation entry points: text, streaming, stop strings and token-level generation.

use crate::error::Result;
use crate::rng::Rng;
use crate::slm::sampling::SamplingParams;
use crate::slm::GenerativeSLM;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub(super) use part_d::*;
