//! Tool discovery (`find_tool`), subprocess execution (`run_tool`), and `gpt2`
//! GGUF validation (`runnable_summary`, `plain_gguf_warning`).

use ferrum_core::Gguf;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub(super) use part_b::*;
