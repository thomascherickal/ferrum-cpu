//! Import a GGUF checkpoint's **own** tokenizer (G-T) so an imported
//! [`crate::llm::LlamaModel`] can be driven with *text* rather than raw token
//! IDs. A GGUF file stores its vocabulary, merges, and special-token IDs in the
//! `tokenizer.ggml.*` metadata; this module parses that table with zero
//! dependencies and offers `encode` / `decode`.
//!
//! Two tokenizer families cover essentially all current GGUF SLMs:
//!
//! * **BPE / `gpt2`** (Llama-3, Qwen2, GPT-2, Mistral-bpe): byte-level
//!   byte-pair encoding. `encode` is the real merge-rank BPE; `decode` is exact.
//! * **SPM / `llama`** (Llama-1/2, many SentencePiece models): `decode` is exact
//!   (handles the `▁` space marker and `<0xXX>` byte-fallback tokens); `encode`
//!   is a **greedy longest-match approximation** of SentencePiece's unigram
//!   Viterbi search — good enough to prompt a model, but **not guaranteed
//!   token-for-token identical** to the reference. The byte fallback keeps it
//!   total (any input encodes to *something* valid).
//!
//! The BPE pre-tokenizer here is a dependency-free approximation of GPT-2's
//! regex (it has no `regex` crate): it groups letters, digits, and symbol runs
//! and attaches a single leading space to the following word. For typical
//! prompts this matches; for exotic whitespace it can differ. Where exactness
//! matters, the CLI also accepts explicit token IDs (`--ids`).
mod accessors;
mod bpe;
mod from_gguf;
mod meta;
mod pretok;
mod spm;
mod tables;

#[cfg(test)]
use self::pretok::pretokenize;
#[cfg(test)]
use self::tables::gpt2_byte_tables;
use crate::error::InferError;
#[cfg(test)]
use crate::gguf::Gguf;
use std::collections::HashMap;

/// SentencePiece's visible space marker (U+2581, "▁").
const SPM_SPACE: char = '\u{2581}';

fn fmt(msg: &str) -> InferError {
    InferError::Format(msg.to_string())
}

/// Which tokenizer family a GGUF declares in `tokenizer.ggml.model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokModel {
    /// Byte-level BPE (`gpt2` / `bpe`): Llama-3, Qwen2, GPT-2, …
    Bpe,
    /// SentencePiece unigram (`llama` / `spm`): Llama-1/2, …
    Spm,
}

/// A tokenizer reconstructed from a GGUF metadata table.
pub struct GgufTokenizer {
    model: TokModel,
    /// id → token piece, exactly as stored in the GGUF.
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// BPE merge ranks keyed by the `left\0right` piece pair (lower = earlier).
    /// A single joined `String` key (with a NUL separator, which never occurs in
    /// a GPT-2 byte-encoded piece) lets the hot merge scan look up pairs through
    /// a reused buffer with **zero per-pair allocation** (`get(&str)` via
    /// `Borrow`), instead of cloning both pieces into a `(String, String)` key.
    merges: HashMap<String, u32>,
    /// Longest vocabulary token in **chars** — bounds the SPM longest-match
    /// window so `encode_spm` is O(n·max_token_len), not O(n³).
    max_token_len: usize,
    /// SPM `<0xXX>` byte-fallback tokens: raw byte → token id.
    byte_to_id: HashMap<u8, u32>,
    /// GPT-2 byte ↔ printable-unicode tables (BPE only).
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    bos: Option<u32>,
    eos: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` (llama.cpp default: true for SPM, false for BPE).
    add_bos: bool,
}

#[cfg(test)]
mod tests;
