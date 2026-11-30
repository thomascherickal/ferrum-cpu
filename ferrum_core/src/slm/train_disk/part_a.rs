use super::*;

pub(super) const BASE_VOCAB: usize = 256;

/// Byte-size threshold above which CLI and GUI training automatically stream a BPE text corpus
/// from disk through a temporary [`TokenFile`] instead of reading the whole file into RAM (8 MiB).
pub const STREAM_CORPUS_THRESHOLD: u64 = 8 * 1024 * 1024;

pub(super) static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// RAII guard that removes a temporary [`TokenFile`] when dropped.
pub(crate) struct TempTokenFile {
    pub(super) path: PathBuf,
}

impl TempTokenFile {
    pub(super) fn new(corpus_path: &Path) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let stem = corpus_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("corpus");
        let name = format!(
            "ferrum_stream_{}_{}_{}.tok.gguf",
            stem,
            std::process::id(),
            seq
        );
        Self {
            path: std::env::temp_dir().join(name),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTokenFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Stream-encode `reader` with `tok` (converting every [`DOC_SEP`] to `tok.eos_id()` when
/// registered) and pass encoded chunks to `push`. Bounded memory (`~64 KiB` buffer).
pub(super) fn encode_reader_docs<R: BufRead>(
    mut reader: R,
    tok: &ByteBpeTokenizer,
    mut push: impl FnMut(&[u32]) -> Result<()>,
) -> Result<()> {
    let eos = tok.eos_id().map(|e| e as u32);
    let mut buf = String::new();
    let mut line = String::new();
    let mut ids = Vec::new();
    let mut emit_segment = |segment: &str| -> Result<()> {
        for (i, part) in segment.split(DOC_SEP).enumerate() {
            ids.clear();
            if i > 0 {
                if let Some(e) = eos {
                    ids.push(e);
                }
            }
            ids.extend(tok.encode(part).into_iter().map(|id| id as u32));
            push(&ids)?;
        }
        Ok(())
    };
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if !buf.is_empty() {
                emit_segment(&buf)?;
            }
            break;
        }
        buf.push_str(&line);
        if buf.len() >= (1 << 16) && !line.trim_end_matches(['\r', '\n']).is_empty() {
            let split = buf.len().saturating_sub(usize::from(buf.ends_with('\n')));
            emit_segment(&buf[..split])?;
            buf.drain(..split);
        }
    }
    Ok(())
}
