use super::*;

/// The GGUF header (metadata, directory, alignment padding) for `n` tokens in `docs` documents.
/// Every count is a fixed-width integer, so its length does not depend on `n` or `docs`:
/// the writer emits a placeholder first and rewrites it in place once the counts are known.
pub(in super::super) fn header_bytes(meta: &TokenFileMeta, n: u64, docs: u64) -> Vec<u8> {
    let (ty, _) = element_type(meta.vocab_size);
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String(TOKEN_FILE_ARCH.into()),
    )
    .meta("ferrum.tokens.version", MetaValue::U32(VERSION))
    .meta(
        "ferrum.tokens.vocab_size",
        MetaValue::U32(meta.vocab_size as u32),
    )
    .meta("ferrum.tokens.token_count", MetaValue::U64(n))
    .meta("ferrum.tokens.document_count", MetaValue::U64(docs))
    .meta(
        "ferrum.tokens.tokenizer_sha256",
        MetaValue::String(meta.tokenizer_sha256.clone()),
    );
    if let Some(eos) = meta.eos_id {
        b.meta("ferrum.tokens.eos_id", MetaValue::U32(eos));
    }
    // A tensor that claims `n` ids but carries no data yields exactly the header bytes.
    b.tensor(TENSOR, &[n], ty, Vec::new());
    b.into_bytes()
}

/// Receives the ids of a token file being written (see [`write_token_file`]).
pub struct TokenSink<'a> {
    pub(super) w: BufWriter<&'a mut std::fs::File>,
    pub(super) meta: &'a TokenFileMeta,
    pub(super) wide: bool,
    pub(super) tokens: u64,
    pub(super) eos_seen: u64,
}

impl TokenSink<'_> {
    /// Ids pushed so far.
    pub fn len(&self) -> u64 {
        self.tokens
    }

    /// True when no id was pushed yet.
    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    /// Append `ids`; one outside the vocabulary is an error (nothing is kept).
    pub fn push(&mut self, ids: &[u32]) -> Result<()> {
        for &id in ids {
            if id as usize >= self.meta.vocab_size {
                return Err(InferError::Format(format!(
                    "token {} is id {id}, outside the vocabulary of {}",
                    self.tokens, self.meta.vocab_size
                )));
            }
            self.eos_seen += u64::from(self.meta.eos_id == Some(id));
            if self.wide {
                self.w.write_all(&id.to_le_bytes())?;
            } else {
                self.w.write_all(&(id as i16).to_le_bytes())?;
            }
            self.tokens += 1;
        }
        Ok(())
    }
}
