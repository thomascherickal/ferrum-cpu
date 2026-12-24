//! The logic of the browser `TransformerSLMModel` as plain Rust returning `Result<_, String>`, so
//! it is tested natively; `lib.rs` only forwards each call and turns the `String` into a `JsValue`.

use ferrum_core::layer::{Embedding, KvCache, TransformerBlock};
use ferrum_core::{from_bytes, Sequential, TaskType, Tensor};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod sampling;

pub(crate) use part_a::*;
