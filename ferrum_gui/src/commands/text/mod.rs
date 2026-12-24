//! Corpus text commands: download, clean, save and read text files.

use crate::infra::error::CmdError;
use crate::infra::http::http_agent;
use crate::infra::paths::checked_path;
use crate::infra::progress::{Progress, Tap, Throttle};
use ferrum_core::{clean_corpus, corpus_stats, CleanOptions};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;
use tauri::{AppHandle, Emitter, Runtime};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod url_guard;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
use url_guard::check_public_url;
