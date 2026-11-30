//! Decoding controls and the temperature / top-k / top-p / repetition-penalty sampler.

use crate::rng::Rng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub(crate) use part_b::*;
pub(crate) use part_c::*;
