use super::*;

pub(super) fn lm_tokens_from_bpe(
    tok: &ByteBpeTokenizer,
    corpus: &str,
    context_len: usize,
) -> Result<LmTokens> {
    let tokens = narrow_ids(tok.encode_docs(corpus))?;
    if tokens.len() < context_len + 1 {
        return Err(InferError::DimMismatch(
            "BPE-tokenized corpus must be longer than the context window".into(),
        ));
    }
    vprintln!(
        "[slm::tokenize_for_lm] BPE: vocab={}, {} tokens",
        tok.vocab_size(),
        tokens.len()
    );
    Ok(LmTokens {
        vocab_size: tok.vocab_size(),
        tokens,
        class_names: Vec::new(),
        tokenizer_state: tok.encode_state(),
    })
}

/// Token ids as `u32` with no spare capacity. An id beyond `u32` cannot occur
/// (the vocabulary is far smaller) but is an error rather than a wrap.
pub(super) fn narrow_ids(ids: Vec<usize>) -> Result<Vec<u32>> {
    let mut out = ids
        .into_iter()
        .map(|i| u32::try_from(i).map_err(|_| InferError::Format(format!("token id {i} > u32"))))
        .collect::<Result<Vec<u32>>>()?;
    out.shrink_to_fit();
    Ok(out)
}

/// Tokenize a corpus into (sorted vocabulary, token-ID stream) for
/// transformer training. The vocabulary always includes ' ' and '\n'.
pub fn tokenize_corpus(corpus: &str, context_len: usize) -> Result<(Vec<char>, Vec<usize>)> {
    let (vocab, ids) = tokenize_chars(corpus, context_len)?;
    Ok((vocab, ids.into_iter().map(|i| i as usize).collect()))
}

/// [`tokenize_corpus`] with the ids held as `u32` (a char vocabulary is at most
/// the Unicode scalar count, far below `u32::MAX`).
pub(super) fn tokenize_chars(corpus: &str, context_len: usize) -> Result<(Vec<char>, Vec<u32>)> {
    let chars: Vec<char> = corpus.chars().filter(|&c| c != '\r').collect();
    if chars.len() < context_len + 1 {
        return Err(InferError::DimMismatch(
            "Corpus must be longer than the context window".into(),
        ));
    }
    let vocab_vec = corpus_vocab(corpus);
    let tokens: Vec<u32> = chars
        .iter()
        .map(|c| vocab_vec.binary_search(c).unwrap_or(0) as u32)
        .collect();
    Ok((vocab_vec, tokens))
}
