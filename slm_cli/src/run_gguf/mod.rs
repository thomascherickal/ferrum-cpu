//! `run-gguf`: generate from an imported (Llama/Qwen-style) GGUF.

use crate::args::*;
use crate::memory::*;
use crate::util::*;
use crate::validate::*;
use std::time::Instant;

mod cmd;
mod flags;
mod generate;
mod guard;
mod open;
mod prompt;

use flags::{parse_flags, precision};
use generate::generate;
use guard::memory_guard;
use open::open_model;
use prompt::prompt_ids;

pub(crate) use cmd::cmd_run_gguf;

// ─────────────────────────────────────────────────────────────────────────────
// finetune-gguf: fine-tune an imported llama/qwen2 GGUF on a text corpus
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
