use super::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gui_prep_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn params(inputs: &[&Path], out: &Path) -> PrepareParams {
    PrepareParams {
        inputs: inputs.iter().map(|p| p.to_string_lossy().into()).collect(),
        out_dir: out.to_string_lossy().into(),
        val_frac: 0.1,
        test_frac: 0.1,
        seed: 7,
        min_chars: 10,
        max_chars: 0,
        doc_sep: DOC_SEP.into(),
        dedup: true,
        nfkc: true,
        lowercase: false,
        strip_gutenberg: false,
        lossy: false,
    }
}

/// Two files and a folder: many short documents, some duplicates, a too-short one.
fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let docs: Vec<String> = (0..300)
        .map(|i| format!("Document number {i} says: the quick brown fox \u{FB01}nds a lazy dog."))
        .collect();
    let a = dir.join("a.txt");
    let mut text = docs[..150].join(DOC_SEP);
    text.push_str(DOC_SEP);
    text.push_str(&docs[0]); // a duplicate
    text.push_str(DOC_SEP);
    text.push_str("tiny"); // too short
    std::fs::write(&a, text).unwrap();
    let sub = dir.join("more");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("b.txt"), docs[150..].join(DOC_SEP)).unwrap();
    std::fs::write(sub.join(".hidden"), "ignored").unwrap();
    (a, sub)
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap()
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
