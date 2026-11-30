//! `export-ollama`: Modelfile generation, preview, execution, and CLI entry point.

use super::find::{
    find_tool, home_fallback, path_err, run_tool, runnable_summary, show_command, GgufSummary,
};

use super::{Preview, CANCELLED};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
