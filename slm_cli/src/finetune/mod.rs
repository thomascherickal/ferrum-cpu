//! `finetune-gguf`: AdamW fine-tuning of an imported GGUF.

use crate::args::*;
use crate::memory::*;
use crate::util::*;
use crate::validate::*;
use std::time::Instant;

mod cmd;
mod epochs;
mod flags;
mod load;
mod save;
mod trainer;

use epochs::train_epochs;
use load::{corpus_tokens, open_model};
use save::{print_sample, save_checkpoint};
use trainer::trainer;

pub(crate) use cmd::cmd_finetune_gguf;

// ─────────────────────────────────────────────────────────────────────────────
// export-gguf: re-quantize / export an imported llama/qwen2 GGUF checkpoint
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
