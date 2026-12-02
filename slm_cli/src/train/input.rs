use super::*;

/// What `train` learns from: text held in memory, a large text file streamed from disk, or a
/// pre-tokenized file streamed from disk (with the tokenizer it was made with).
pub(crate) enum Input<'a> {
    Text(&'a str),
    DiskText(&'a std::path::Path),
    Tokens(&'a mut TokenFile, &'a ByteBpeTokenizer),
}

/// True when `corpus_path` is a BPE text file whose byte size is at least `threshold`, so it
/// should be streamed from disk instead of loaded into RAM.
pub(crate) fn stream_threshold() -> u64 {
    std::env::var("FERRUM_STREAM_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(ferrum_core::STREAM_CORPUS_THRESHOLD)
}

pub(crate) fn should_stream_text_corpus(
    corpus_path: &str,
    vocab_size: usize,
    threshold: u64,
) -> bool {
    vocab_size >= 256
        && std::fs::metadata(corpus_path)
            .map(|m| m.is_file() && m.len() >= threshold)
            .unwrap_or(false)
}
