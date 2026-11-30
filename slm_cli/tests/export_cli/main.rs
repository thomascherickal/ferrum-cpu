//! Binary-spawn happy-path test for the `export-gguf` subcommand.
//!
//! The library round-trip (`tests/tests/test_gguf_export.rs` in the
//! `integration_tests` crate) covers `llama_gguf_bytes` directly, but the
//! actual `train_transformer export-gguf` subcommand — its arg parsing,
//! streamed open, and file write — was otherwise untested. This spawns the
//! real binary against a tiny synthetic `llama` GGUF and confirms the output
//! re-opens and re-loads as a runnable model.

#[path = "../common/mod.rs"]
mod common;

use common::{letter_vocab, tiny_llama_gguf_bytes, tiny_llama_gguf_with_tokens};
use ferrum_core::Gguf;

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_ft_cli_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tt(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .expect("failed to spawn train_transformer")
}

fn text(o: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
