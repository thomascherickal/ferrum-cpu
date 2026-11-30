//! The text API behind the `Slm` browser class, in plain Rust so it runs (and is tested) natively.
//!
//! Everything here is a thin layer over [`ferrum_core::GenerativeSLM`]: the same tokenizer, the
//! same sampler and the same RNG as the CLI, so a prompt, a seed and the sampling knobs give the
//! same text in the browser as in `train_transformer generate`. Errors are plain strings; the
//! wasm class turns them into `JsError`.

use ferrum_core::slm::hex_to_char;
use ferrum_core::{ByteBpeTokenizer, GenStream, GenerativeSLM, Rng, SamplingParams, TaskType};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
