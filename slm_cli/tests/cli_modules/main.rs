//! Per-subcommand integration tests for the modules split out of `main.rs`: usage errors,
//! the train-or-load paths, and every `run-gguf` / `export-gguf` / `finetune-gguf` branch
//! that needs a real (tiny, synthetic) `llama` GGUF.

#[path = "../common/mod.rs"]
mod common;

use common::{letter_vocab, tiny_llama_gguf};
use ferrum_core::MetaValue;
use std::path::PathBuf;
use std::process::Command;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_mods_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// (success, stdout + stderr)
fn tt(args: &[&str]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr),
    )
}

/// (success, stdout, stderr)
fn tt_split(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).to_string(),
        String::from_utf8_lossy(&o.stderr).to_string(),
    )
}

fn s(p: &std::path::Path) -> &str {
    p.to_str().unwrap()
}

fn llama_file(d: &std::path::Path, name: &str, bytes: Vec<u8>) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
