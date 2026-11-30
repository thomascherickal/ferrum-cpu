//! D5/D16/D20: nonsense numeric settings are rejected up front, naming the flag.

#[path = "../common/mod.rs"]
mod common;

use common::{letter_vocab, tiny_llama_gguf_with_tokens};
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_numf_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tt_env(args: &[&str], env: &[(&str, &str)]) -> (bool, String, String) {
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into(),
        String::from_utf8_lossy(&o.stderr).into(),
    )
}

fn corpus(d: &Path) -> String {
    let c = d.join("c.txt");
    std::fs::write(&c, "the cat sat on the mat. ".repeat(40)).unwrap();
    c.to_str().unwrap().to_string()
}

const TINY: [&str; 10] = [
    "--context",
    "8",
    "--embed",
    "16",
    "--heads",
    "2",
    "--blocks",
    "1",
    "--hidden",
    "32",
];

mod part_a;
