//! `run` and `generate`: sample text from a Ferrum model.

use crate::args::*;
use crate::train::*;
use crate::util::*;
use crate::validate::*;
use ferrum_core::{GenerativeSLM, Rng};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
pub(crate) use part_b::*;
