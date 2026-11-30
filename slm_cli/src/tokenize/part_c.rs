use super::*;

/// The `tokenize` command: check the paths, read the tokenizer, stream the corpus into `out`.
pub fn tokenize(
    o: &TokenizeOptions,
    progress: &mut dyn FnMut(TokenizeProgress),
) -> Result<TokenizeReport, String> {
    check_distinct_paths(&[
        ("the corpus", &o.input),
        ("--tokenizer", &o.tokenizer),
        ("--out", &o.out),
    ])?;
    let tok_bytes = std::fs::read(&o.tokenizer).map_err(|e| {
        format!(
            "cannot read tokenizer {}: {e} (create one with `train <corpus.txt> <model.gguf> --tokenizer {}`)",
            o.tokenizer, o.tokenizer
        )
    })?;
    let tok = ByteBpeTokenizer::from_gguf_bytes(&tok_bytes).map_err(|e| e.to_string())?;
    check_writable(&o.out)?;
    let files = expand_inputs(std::slice::from_ref(&o.input), Path::new(&o.out))
        .map_err(|e| e.to_string())?;
    if files.is_empty() {
        return Err(format!("no files found under {}", o.input));
    }
    let (tokens, documents, bytes_in, bytes_out) = tokenize_files(
        &files,
        &tok,
        sha256_hex(&tok_bytes),
        &o.doc_sep,
        &o.out,
        &o.stop,
        progress,
    )?;
    Ok(TokenizeReport {
        tokens,
        documents,
        bytes_in,
        bytes_out,
        vocab_size: tok.vocab_size(),
        files: files.len(),
    })
}
