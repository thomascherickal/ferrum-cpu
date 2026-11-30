use super::*;

/// Translates a character into its exact lowercase hex-string representation.
pub fn char_to_hex(ch: char) -> String {
    format!("{:x}", ch as u32)
}

/// Decodes an exact hex-string representation back into its character representation.
pub fn hex_to_char(hex: &str) -> char {
    let code = u32::from_str_radix(hex, 16).unwrap_or(32); // Fallback to space on parse error
    std::char::from_u32(code).unwrap_or(' ')
}

/// The sorted character vocabulary of a corpus (always includes ' ' and '\n',
/// never '\r').
pub fn corpus_vocab(corpus: &str) -> Vec<char> {
    let mut vocab: HashSet<char> = corpus.chars().filter(|&c| c != '\r').collect();
    vocab.insert(' ');
    vocab.insert('\n');
    let mut vocab_vec: Vec<char> = vocab.into_iter().collect();
    vocab_vec.sort();
    vocab_vec
}

/// Everything the token-ID language-model paths need to size a network and
/// describe it in metadata, produced by [`tokenize_for_lm`].
pub(in super::super) struct LmTokens {
    /// Token-ID stream over the whole corpus, held as `u32` (half the RAM of
    /// `usize`) and widened where a training window is cut.
    pub(in super::super) tokens: Vec<u32>,
    /// Number of distinct token IDs to embed and predict (the model's
    /// embedding rows and LM-head width).
    pub(in super::super) vocab_size: usize,
    /// Per-class hex code-point names for character-level models; empty for BPE
    /// (where decoding goes through the stored tokenizer instead).
    pub(in super::super) class_names: Vec<String>,
    /// Serialized BPE merge list; empty for character-level models.
    pub(in super::super) tokenizer_state: String,
}

/// [`tokenize_for_lm`], reusing (or creating) `cfg.tokenizer_path` for BPE.
pub(in super::super) fn tokenize_for_lm_cfg(
    corpus: &str,
    cfg: &TransformerConfig,
) -> Result<LmTokens> {
    let path = std::path::Path::new(&cfg.tokenizer_path);
    if cfg.vocab_size == 0 || cfg.tokenizer_path.is_empty() {
        return tokenize_for_lm(corpus, cfg.context_len, cfg.vocab_size);
    }
    let tok = if path.exists() {
        vprintln!("[slm::tokenize] reusing tokenizer {}", path.display());
        ByteBpeTokenizer::from_gguf_bytes(&std::fs::read(path)?)?
    } else {
        let tok = ByteBpeTokenizer::train_with_docs(corpus, cfg.vocab_size)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        crate::fs_atomic::atomic_write(&cfg.tokenizer_path, &tok.to_gguf_bytes())?;
        tok
    };
    lm_tokens_from_bpe(&tok, corpus, cfg.context_len)
}

/// Tokenize `corpus` for the transformer / embedded language-model paths.
///
/// `vocab_size == 0` selects character-level tokenization (the sorted corpus
/// vocabulary, identical to [`tokenize_corpus`]). `vocab_size >= 256` trains a
/// byte-level [`ByteBpeTokenizer`] of that target size and encodes the corpus
/// with it, so the same trainer, QAT, and GGUF serialization work unchanged on
/// subword tokens. Values in `1..256` are rejected (the 256-byte base
/// vocabulary is irreducible).
pub(in super::super) fn tokenize_for_lm(
    corpus: &str,
    context_len: usize,
    vocab_size: usize,
) -> Result<LmTokens> {
    if vocab_size == 0 {
        let (vocab_vec, tokens) = tokenize_chars(corpus, context_len)?;
        let class_names = vocab_vec.iter().map(|&ch| char_to_hex(ch)).collect();
        return Ok(LmTokens {
            vocab_size: vocab_vec.len(),
            tokens,
            class_names,
            tokenizer_state: String::new(),
        });
    }
    let tok = ByteBpeTokenizer::train_with_docs(corpus, vocab_size)?;
    lm_tokens_from_bpe(&tok, corpus, context_len)
}
