//! The imported-GGUF path through the real binary with a synthetic tiny llama (dim 8, 2 layers):
//! finetune-gguf, export-gguf --resume, run-gguf on the base plus checkpoint versus the exported
//! file, and the Ollama/LM Studio Modelfile export (never contacting either tool).

#[path = "../common/mod.rs"]
mod common;

use common::{letter_vocab, tiny_llama_gguf_with_tokens};

use ferrum_core::{Gguf, GgufBuilder, MetaValue};

use std::path::PathBuf;

use std::process::{Command, Output};

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
