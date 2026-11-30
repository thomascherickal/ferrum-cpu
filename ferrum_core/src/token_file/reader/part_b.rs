use super::*;

impl TokenFile {
    /// Open and validate `path`: GGUF header, `ferrum-tokens` architecture, version, metadata,
    /// one 1-D integer `tokens` tensor whose length matches `token_count` and lies inside the
    /// file (a truncated file fails here). The ids themselves are range-checked as they are read.
    pub fn open(path: &str) -> Result<Self> {
        let g = Gguf::open(path)?;
        if g.architecture() != Some(TOKEN_FILE_ARCH) {
            return Err(bad(format!(
                "{path} is not a {TOKEN_FILE_ARCH} file (general.architecture = {:?})",
                g.architecture()
            )));
        }
        let num = |key: &str| {
            g.meta(&format!("ferrum.tokens.{key}"))
                .and_then(MetaValue::as_usize)
                .ok_or_else(|| bad(format!("{path}: key 'ferrum.tokens.{key}' missing")))
        };
        if num("version")? != VERSION as usize {
            return Err(bad(format!("{path}: unsupported token file version")));
        }
        let vocab_size = num("vocab_size")?;
        if vocab_size == 0 || vocab_size > i32::MAX as usize {
            return Err(bad(format!("{path}: vocab_size {vocab_size} out of range")));
        }
        let tokens = num("token_count")?;
        let documents = num("document_count")? as u64;
        let eos_id = match g.meta("ferrum.tokens.eos_id") {
            None => None,
            Some(v) => Some(
                v.as_usize()
                    .filter(|&e| e < vocab_size)
                    .ok_or_else(|| bad(format!("{path}: eos_id is outside the vocabulary")))?
                    as u32,
            ),
        };
        let tokenizer_sha256 = g
            .meta("ferrum.tokens.tokenizer_sha256")
            .and_then(MetaValue::as_str)
            .ok_or_else(|| {
                bad(format!(
                    "{path}: key 'ferrum.tokens.tokenizer_sha256' missing"
                ))
            })?
            .to_string();
        let (ty, width) = element_type(vocab_size);
        let t = match g.tensors.as_slice() {
            [t] if t.name == TENSOR => t,
            _ => {
                return Err(bad(format!(
                    "{path}: expected exactly one '{TENSOR}' tensor"
                )))
            }
        };
        if t.ggml_type != ty || t.dims != [tokens as u64] {
            return Err(bad(format!(
                "{path}: tensor '{TENSOR}' must be 1-D [{tokens}] of type {ty} for a vocabulary of {vocab_size}"
            )));
        }
        let data_start = (g.data_offset() as u64)
            .checked_add(t.offset)
            .ok_or_else(|| bad(format!("{path}: tensor offset overflows")))?;
        // `Gguf::open` has already checked every tensor's extent against the file, and the
        // tensor is exactly `tokens` ids of `width` bytes, so a truncated file never gets here.
        Ok(Self {
            file: File::open(path)?,
            data_start,
            width,
            tokens,
            vocab_size,
            documents,
            eos_id,
            tokenizer_sha256,
            scratch: Vec::new(),
        })
    }

    /// Number of ids in the file.
    pub fn len(&self) -> usize {
        self.tokens
    }

    /// True when the file holds no ids.
    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    /// Vocabulary size of the tokenizer the ids came from.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of documents in the file.
    pub fn documents(&self) -> u64 {
        self.documents
    }
}
