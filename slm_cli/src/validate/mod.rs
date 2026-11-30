//! Flag-value validation shared by `train`, `generate`, `run-gguf` and `finetune-gguf`.

use crate::args::*;

pub(crate) use slm_cli::outputs::{check_distinct_paths, check_writable};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
pub(crate) use part_b::*;
