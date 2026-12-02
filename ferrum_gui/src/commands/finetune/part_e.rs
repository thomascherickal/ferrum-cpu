use super::*;

/// Step 2 of [`finetune_inner`]: read + tokenize the corpus, record its identity, and pick
/// the sequence length and batch.
pub(super) fn read_corpus(
    p: &FinetuneParams,
    tok: &GgufTokenizer,
    context_len: usize,
) -> Result<(Vec<usize>, String, usize, usize), String> {
    let text = clean(
        std::fs::read_to_string(&p.corpus_path),
        &format!("cannot read corpus {}", p.corpus_path),
    )?;
    if text.trim().is_empty() {
        cleanup();
        return Err(format!("corpus {} is empty", p.corpus_path));
    }
    let tokens = corpus_tokens(tok, &text);
    // The corpus identity the checkpoint records and a resume checks (the CLI's rule).
    let corpus_id = clean(
        slm_cli::hash::file_id(&p.corpus_path),
        &format!("cannot read corpus {}", p.corpus_path),
    )?;

    let seq = p.seq_len.min(context_len).max(2);
    let batch = p.batch_size.max(1);
    if tokens.len() < seq {
        cleanup();
        return Err(format!(
            "corpus tokenized to {} tokens but sequence length is {seq}; supply more text",
            tokens.len()
        ));
    }
    Ok((tokens, corpus_id, seq, batch))
}

/// The corpus token stream, identical to the CLI's: BOS only when the GGUF asks for it.
pub(super) fn corpus_tokens(tok: &GgufTokenizer, text: &str) -> Vec<usize> {
    let mut tokens: Vec<usize> = tok.prefix_bos().into_iter().collect();
    tokens.extend(tok.encode(text));
    tokens
}

/// Worker threads for the run (`0` = Ferrum's pool).
pub(super) fn thread_count(threads: usize) -> usize {
    if threads == 0 {
        ferrum_core::num_threads()
    } else {
        threads
    }
}
