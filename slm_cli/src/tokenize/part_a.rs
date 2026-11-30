use super::*;

pub struct TokenizeOptions {
    /// A file or a folder of text files.
    pub input: String,
    /// The tokenizer file (`ferrum-tokenizer` GGUF) the ids come from.
    pub tokenizer: String,
    /// The `ferrum-tokens` file to write.
    pub out: String,
    pub doc_sep: String,
    /// Polled between documents; a stop ends the run with no file written.
    pub stop: StopCondition,
}

/// Reported at the start of every input file and about every [`PROGRESS_EVERY`] documents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizeProgress {
    pub file: usize,
    pub files: usize,
    pub path: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub tokens: u64,
}

pub const PROGRESS_EVERY: u64 = 2048;

/// The message of a run ended by `TokenizeOptions::stop`.
pub const CANCELLED: &str = "tokenize cancelled; no file was written";

#[derive(Clone, Debug)]
pub struct TokenizeReport {
    pub tokens: u64,
    pub documents: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub vocab_size: usize,
    pub files: usize,
}

/// Encode `files` (in order) with `tok` and write the ids to `out`. Each file is streamed
/// document by document (memory is the largest document plus a 1 MiB chunk), and the ids are
/// exactly those of `tok.encode_docs` over the files joined with the separator: an EOS id
/// between every two documents, including across file boundaries. Returns
/// `(tokens, documents, bytes read, bytes written)`.
pub fn tokenize_files(
    files: &[PathBuf],
    tok: &ByteBpeTokenizer,
    tokenizer_sha256: String,
    sep: &str,
    out: &str,
    stop: &StopCondition,
    progress: &mut dyn FnMut(TokenizeProgress),
) -> Result<(u64, u64, u64, u64), String> {
    let eos = tok.eos_id().ok_or(
        "the tokenizer has no <|endoftext|> id; retrain it (a current `train` run always adds one)",
    )?;
    let meta = TokenFileMeta {
        vocab_size: tok.vocab_size(),
        eos_id: Some(eos as u32),
        tokenizer_sha256,
    };
    let mut bytes_in = 0u64;
    let stats = write_token_file(out, &meta, |sink| {
        bytes_in = encode_files(files, tok, eos, sep, stop, progress, &mut |ids| {
            sink.push(ids)
        })?;
        if sink.is_empty() {
            return Err(InferError::Format(
                "the corpus is empty: no tokens to write".into(),
            ));
        }
        Ok(())
    })
    .map_err(|e| {
        let text = e.to_string();
        // The library wraps the callback's message; a stop keeps its own plain text.
        if text.ends_with(CANCELLED) {
            CANCELLED.to_string()
        } else {
            text
        }
    })?;
    Ok((stats.tokens, stats.documents, bytes_in, stats.bytes))
}
