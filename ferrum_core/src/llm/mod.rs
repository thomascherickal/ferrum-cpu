//! Llama/Qwen-family decoder blocks — the architecture modern GGUF checkpoints
//! use, which Ferrum's original [`crate::layer::TransformerBlock`] (learned
//! positions + LayerNorm + ReLU) does not implement. This module adds:
//!
//! * [`RmsNorm`]   — RMS normalization (no mean subtraction, weight-only).
//! * [`apply_rope`] — rotary position embeddings (NORM and NEOX conventions).
//! * [`Attention`] — grouped-query attention (GQA) with RoPE and a KV cache.
//! * [`FeedForward`] — the SwiGLU gated FFN (`down(silu(gate(x)) · up(x))`).
//! * [`LlamaBlock`] — a pre-norm decoder block wiring the two above.
//! * [`LlamaModel`] — token embedding → blocks → final RMSNorm → LM head, with
//!   both a full-sequence forward and an O(context)/token KV-cached path, plus
//!   sampling-based generation.
//!
//! All projections are Ferrum [`Linear`]s, so they inherit the int4/int8
//! in-memory path and the fused/threaded kernels automatically. The
//! [`crate::gguf`] importer maps a GGUF file's tensors onto a [`LlamaModel`].
//!
//! Correctness here is established two ways: each primitive is checked against
//! its closed-form definition, and the cached decode path is checked to match an
//! **independent** full-attention implementation row-for-row (see the tests).
//! Bit-exact parity with llama.cpp on a real checkpoint is *not* claimed — that
//! needs a multi-GB file to run against — but the math and the GGUF tensor
//! mapping are unit-covered.

use crate::error::{InferError, Result};
use crate::layer::{Layer, Linear};
use crate::rng::Rng;
use crate::slm::sample_with_params;

pub use crate::slm::SamplingParams;

use crate::tensor::Tensor;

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

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
pub use part_e::*;
pub use part_f::*;
