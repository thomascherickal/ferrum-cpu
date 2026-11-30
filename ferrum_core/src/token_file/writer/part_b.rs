use super::*;

/// Write a `ferrum-tokens` GGUF to `path` in one pass with O(1) memory: `produce` pushes ids into
/// the [`TokenSink`] (a placeholder header, then the ids through a 1 MiB buffer, then the header
/// rewritten with the real counts). The file appears at `path` only when complete (temp file +
/// rename); an error from `produce`, or an id `>= meta.vocab_size`, aborts the write and is
/// returned, leaving any existing file untouched.
///
/// Ceiling: a `u32` vocabulary and `u64` token count; 2 bytes per token while the vocabulary is
/// at most 32768, else 4.
pub fn write_token_file(
    path: &str,
    meta: &TokenFileMeta,
    produce: impl FnOnce(&mut TokenSink) -> Result<()>,
) -> Result<TokenFileStats> {
    let bad = |m: String| InferError::Format(m);
    if meta.vocab_size == 0 || meta.vocab_size > i32::MAX as usize {
        return Err(bad(format!("vocab_size {} out of range", meta.vocab_size)));
    }
    if meta.eos_id.is_some_and(|e| e as usize >= meta.vocab_size) {
        return Err(bad("eos_id is outside the vocabulary".into()));
    }
    let (ty, width) = element_type(meta.vocab_size);
    let mut failure: Option<InferError> = None;
    let mut stats = TokenFileStats::default();
    atomic_write_with(path, |f| {
        let placeholder = header_bytes(meta, 0, 0);
        f.write_all(&placeholder)?;
        let mut sink = TokenSink {
            w: BufWriter::with_capacity(1 << 20, &mut *f),
            meta,
            wide: ty == GGML_I32,
            tokens: 0,
            eos_seen: 0,
        };
        if let Err(e) = produce(&mut sink) {
            failure = Some(e);
            return Err(std::io::Error::other("aborted"));
        }
        sink.w.flush()?;
        let (tokens, eos_seen) = (sink.tokens, sink.eos_seen);
        drop(sink);
        stats.tokens = tokens;
        stats.documents = if tokens == 0 { 0 } else { eos_seen + 1 };
        let header = header_bytes(meta, stats.tokens, stats.documents);
        debug_assert_eq!(header.len(), placeholder.len());
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&header)?;
        stats.bytes = header.len() as u64 + tokens * width as u64;
        Ok(())
    })
    .map_err(|e| failure.take().unwrap_or(e))?;
    Ok(stats)
}
