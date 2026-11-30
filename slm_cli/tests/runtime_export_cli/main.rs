//! `export-lmstudio` against a real LM Studio, plus `export-ollama` / `export-lmstudio`
//! checks that run no runtime (refusals, `--modelfile-only`, usage). No test here starts or
//! talks to a real Ollama (removed 2026-11-04 by user decision, `Status.md` §7).
//!
//! Tool-gated: a missing tool skips the test unless `FERRUM_REQUIRE_RUNTIMES=1`.
//! Run with:
//! `FERRUM_REQUIRE_RUNTIMES=1 cargo test -p slm_cli --release --test runtime_export_cli -- --nocapture`
//! (tests that touch a runtime share one lock, so default parallel threads are fine).
//!
//! The tests use llama.cpp's GPT-2 124M Q8_0 GGUF, an untracked file outside this repository
//! (`../../.ferrum-dev/gpt2gguf/gpt2-q8_0.gguf` from `slm_cli/`; override with
//! `FERRUM_TEST_GGUF=/path/to/gpt2.gguf`), and the LM Studio one a real LM Studio install.

#[path = "../common/mod.rs"]
mod common;

use common::{is_required, require_or_skip, require_or_skip_with, tool};

use ferrum_core::{GgufBuilder, MetaValue};

use std::path::{Path, PathBuf};

use std::process::{Command, Stdio};

mod support;
use support::*;

mod part_a;
mod part_b;
