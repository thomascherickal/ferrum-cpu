//! `export-ollama` / `export-lmstudio`: put a Ferrum GGUF into a local runtime
//! with one command. Only `gpt2`-architecture GGUF files run in llama.cpp,
//! so anything else is refused before any tool is touched.

mod find;
mod lmstudio;
mod ollama;

use std::path::PathBuf;

pub use find::{find_tool, plain_gguf_warning, runnable_summary, GgufSummary};

pub use lmstudio::{
    cmd_export_lmstudio, default_lmstudio_repo, export_lmstudio, lmstudio_preview, lmstudio_run,
    LmsRun,
};

pub use ollama::{
    cmd_export_ollama, export_ollama, modelfile_for, ollama_modelfile, ollama_preview, ollama_run,
    write_modelfile, OllamaRun,
};

#[cfg(test)]
pub(super) mod test_support;

#[cfg(test)]
mod tests;

mod part_a;

pub use part_a::*;
