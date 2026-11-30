//! Serialization: GGUF bytes, save / load, and load-or-train.

use crate::error::Result;
use crate::loader::{from_vec, to_bytes};
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::{GenerativeSLM, TokenizerCache};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

use part_b::*;
