//! `info`: describe a GGUF file (a Ferrum model, an imported llama/qwen model, a checkpoint,
//! a token file or a tokenizer file).

use crate::args::*;
use ferrum_core::{GenerativeSLM, Gguf, GgufTokenizer, MetaValue};
use slm_cli::file_kind::FileKind;

// ─────────────────────────────────────────────────────────────────────────────
// run-gguf: import & run an external llama/qwen2 GGUF checkpoint (G-CLI)
// ─────────────────────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

use part_a::*;
pub(crate) use part_b::*;
