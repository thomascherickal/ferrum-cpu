//! The imported-model backend: a Llama/Qwen [`LlamaModel`] with the GGUF's own tokenizer,
//! answering the same three primitives as a Ferrum model with the same JSON shapes.
//!
//! Conventions (Manual §9.7): scoring and generation both prepend the BOS token exactly when
//! the file says so (`prefix_bos`: `add_bos_token` and a BOS id), like `run-gguf` and
//! `eval-gguf`; generation is a raw completion unless the request sets `chat` (then the prompt
//! is wrapped in the file's chat template, as `run-gguf` does), and its prompt is cut from the
//! left to leave room for `max_tokens`; texts longer than the scoring window (the context,
//! at most 512 tokens like `eval-gguf`) are scored in overlapping windows.

use crate::backend::{GenRequest, DEFAULT_MAX_TOKENS};
use ferrum_core::chat_format::{self, ChatFormat};
use ferrum_core::llm_stop::{continuation_text, StopMatcher};

use ferrum_core::{
    Gguf, GgufTokenizer, InferError, LlamaModel, LlamaScore, Result, Rng, SamplingParams,
};

use std::sync::atomic::Ordering;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub(crate) use part_a::*;
