//! Corpus acquisition helpers: cleaning raw text into a shape the SLM training
//! paths expect, and summarising it.
//!
//! Unicode NFKC normalization is provided by the `unicode-normalization` crate.
//! Downloading is intentionally **not** here — `ferrum_core` has no HTTP client. An embedding application (the GUI,
//! a script) fetches bytes however it likes and then calls [`clean_corpus`] /
//! [`corpus_stats`] / [`validate_for_training`], all of which are pure string
//! functions and fully tested.

use crate::error::{InferError, Result};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
pub use part_d::*;
