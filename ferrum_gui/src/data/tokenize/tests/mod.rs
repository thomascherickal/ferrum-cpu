use super::*;
use ferrum_core::{ByteBpeTokenizer, TokenFile};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gui_tok_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn docs(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| format!("Story {i}: a small brown fox jumps over the lazy dog, again and again."))
        .collect()
}

/// A corpus folder (two files, one document boundary between them) and its tokenizer file.
fn setup(dir: &Path) -> (PathBuf, PathBuf, ByteBpeTokenizer, String) {
    let docs = docs(40);
    let joined = docs.join(DOC_SEP);
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("a.txt"), docs[..25].join(DOC_SEP)).unwrap();
    std::fs::write(corpus.join("b.txt"), docs[25..].join(DOC_SEP)).unwrap();
    let tok = ByteBpeTokenizer::train(&joined, 300).unwrap();
    let tokp = dir.join("tok.gguf");
    std::fs::write(&tokp, tok.to_gguf_bytes()).unwrap();
    (corpus, tokp, tok, joined)
}

fn params(corpus: &Path, tok: &Path, out: &Path) -> TokenizeParams {
    TokenizeParams {
        input: corpus.to_string_lossy().into(),
        tokenizer_path: tok.to_string_lossy().into(),
        out_path: out.to_string_lossy().into(),
        doc_sep: DOC_SEP.into(),
    }
}

fn ids(path: &Path) -> Vec<usize> {
    let mut f = TokenFile::open(&path.to_string_lossy()).unwrap();
    let mut got = Vec::new();
    f.read_window(0, f.len(), &mut got).unwrap();
    got.into_iter().map(|i| i as usize).collect()
}

mod part_a;
