use super::*;
use ferrum_core::{TokenFile, DOC_SEP};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_tokenize_lib_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn docs(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| format!("Document {i}: the quick brown fox jumps over the lazy dog."))
        .collect()
}

/// A tokenizer trained on `text`, written to `dir/tok.gguf`.
fn tokenizer(dir: &Path, text: &str) -> (PathBuf, ByteBpeTokenizer) {
    let tok = ByteBpeTokenizer::train(text, 300).unwrap();
    let p = dir.join("tok.gguf");
    std::fs::write(&p, tok.to_gguf_bytes()).unwrap();
    (p, tok)
}

fn options(dir: &Path, input: &Path) -> TokenizeOptions {
    TokenizeOptions {
        input: input.to_string_lossy().into(),
        tokenizer: dir.join("tok.gguf").to_string_lossy().into(),
        out: dir.join("c.tok.gguf").to_string_lossy().into(),
        doc_sep: DOC_SEP.into(),
        stop: StopCondition::none(),
    }
}

fn dummy_progress(_: TokenizeProgress) {}

mod part_a;
mod part_b;
mod part_c;
