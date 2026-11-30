//! D3/D22: every output path is checked before any work starts, and the error names the path.

#[path = "../common/mod.rs"]
mod common;

use common::{letter_vocab, tiny_llama_gguf_with_tokens};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_outp_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tt(args: &[&str]) -> (bool, String, std::time::Duration) {
    let t = Instant::now();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    (o.status.success(), text, t.elapsed())
}

/// A path whose parent is a regular file: unwritable for every user, root included.
fn blocked(d: &Path, leaf: &str) -> String {
    let f = d.join("file");
    std::fs::write(&f, b"x").unwrap();
    f.join("sub").join(leaf).to_str().unwrap().to_string()
}

fn corpus(d: &Path) -> String {
    let c = d.join("c.txt");
    std::fs::write(&c, "the cat sat on the mat. ".repeat(40)).unwrap();
    c.to_str().unwrap().to_string()
}

const TINY: [&str; 12] = [
    "--epochs",
    "2000",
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
mod part_b;
