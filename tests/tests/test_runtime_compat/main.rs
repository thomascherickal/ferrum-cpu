//! Ferrum GGUFs against llama.cpp (plan p0g Task G5): the tokenizer produces the same ids,
//! greedy generation agrees, and quantized files load and run. LM Studio is covered by
//! `slm_cli/tests/runtime_export_cli.rs`; no test runs a real Ollama (`Status.md` §7).
//!
//! Tools are found via `FERRUM_LLAMA_BIN` (dir holding `llama-completion` and
//! `llama-tokenize`), then `~/.local/opt/llama.cpp-b11521`. A missing tool skips the test,
//! unless `FERRUM_REQUIRE_RUNTIMES=1`, which turns the skip into a failure.

use ferrum_core::{GenerativeSLM, Rng, SamplingParams, TransformerConfig};

use std::path::{Path, PathBuf};

use std::sync::OnceLock;

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
