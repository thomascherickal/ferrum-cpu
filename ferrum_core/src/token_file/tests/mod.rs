use super::writer::header_bytes;
use super::*;
use crate::error::{InferError, Result};
use crate::gguf::{MetaValue, GGML_I32};
use crate::gguf_write::GgufBuilder;

fn scratch(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("ferrum_tokfile_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.join("t.tok.gguf").to_str().unwrap().to_string()
}

fn meta(vocab: usize, eos: Option<u32>) -> TokenFileMeta {
    TokenFileMeta {
        vocab_size: vocab,
        eos_id: eos,
        tokenizer_sha256: "ab".repeat(32),
    }
}

/// A deterministic id stream over `0..vocab`.
fn ids(n: usize, vocab: usize) -> Vec<u32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as usize % vocab) as u32
        })
        .collect()
}

fn write(path: &str, v: &[u32], m: &TokenFileMeta) -> Result<TokenFileStats> {
    write_token_file(path, m, |sink| {
        // Pushed in uneven chunks, as a document stream would.
        v.chunks(7).try_for_each(|c| sink.push(c))
    })
}

/// A token-file GGUF with `version`, optionally without the tokenizer hash, carrying `tensors`
/// (each `[2]` I16 ids) instead of the single `tokens` one.
fn raw_token_file(version: u32, with_sha: bool, tensors: &[&str]) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String(TOKEN_FILE_ARCH.into()),
    )
    .meta("ferrum.tokens.version", MetaValue::U32(version))
    .meta("ferrum.tokens.vocab_size", MetaValue::U32(300))
    .meta("ferrum.tokens.token_count", MetaValue::U64(2))
    .meta("ferrum.tokens.document_count", MetaValue::U64(1));
    if with_sha {
        b.meta(
            "ferrum.tokens.tokenizer_sha256",
            MetaValue::String("x".into()),
        );
    }
    for name in tensors {
        b.tensor(name, &[2], crate::gguf::GGML_I16, vec![0; 4]);
    }
    b.into_bytes()
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
