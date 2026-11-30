//! `train_transformer tokenize` through the real binary: the ids in the token file are exactly
//! the ids `ByteBpeTokenizer::encode_docs` gives the same text, the way `train` tokenizes it.

use ferrum_core::{ByteBpeTokenizer, TokenFile, DOC_SEP};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::process::Command;

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ferrum_tokcli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn s(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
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

/// 40 short documents joined by the separator, with a multi-byte character and a CRLF.
fn corpus(n: usize) -> String {
    let words = [
        "the",
        "cat",
        "sat",
        "on",
        "a",
        "mat",
        "é",
        "dog\r\nran",
        "and",
        "then",
    ];
    let mut s = 7u64;
    (0..n)
        .map(|_| {
            (0..12)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    words[(s >> 33) as usize % words.len()]
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join(DOC_SEP)
}

/// Write a vocab-300 tokenizer trained on `text`; returns it with its file bytes.
fn tokenizer(d: &Dir, text: &str) -> (ByteBpeTokenizer, Vec<u8>) {
    let tok = ByteBpeTokenizer::train_with_docs(text, 300).unwrap();
    let bytes = tok.to_gguf_bytes();
    std::fs::write(d.s("tok.gguf"), &bytes).unwrap();
    (tok, bytes)
}

fn all_ids(path: &str) -> (TokenFile, Vec<usize>) {
    let mut f = TokenFile::open(path).unwrap();
    let (mut out, mut ids) = (Vec::new(), Vec::new());
    for start in (0..f.len()).step_by(1000) {
        f.read_window(start, 1000.min(f.len() - start), &mut out)
            .unwrap();
        ids.extend(out.iter().map(|&i| i as usize));
    }
    (f, ids)
}

mod part_a;
mod part_b;
mod part_c;
