//! The model a server answers with: Ferrum's own [`GenerativeSLM`] or an imported Llama/Qwen
//! GGUF ([`Imported`]), behind the three primitives the routes need. Every answer is the JSON
//! object a route returns per request, the same shape for both kinds.

use crate::imported::Imported;
use ferrum_core::{GenerativeSLM, InferError, Result, Rng, SamplingParams};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
