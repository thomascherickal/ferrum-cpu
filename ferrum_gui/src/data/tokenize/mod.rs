//! The Train tab's "Tokenize corpus": `train_transformer tokenize` with the same code
//! (`slm_cli::tokenize`). The text is streamed from disk and the ids are written as they are
//! produced, so a corpus larger than RAM works and nothing passes through the webview. The
//! ids are those of `ByteBpeTokenizer::encode_docs` over the files joined with the separator,
//! and `train` accepts the result in place of the text (detected by content).

use crate::infra::error::CmdError;
use crate::infra::jobs::Job;
use crate::infra::paths::{checked_input, checked_path};
use crate::AppState;
use ferrum_core::{StopCondition, DOC_SEP};
use serde::{Deserialize, Serialize};
use slm_cli::tokenize::{tokenize, TokenizeOptions, TokenizeProgress};
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
