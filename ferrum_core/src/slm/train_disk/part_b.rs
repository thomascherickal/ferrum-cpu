use super::*;

/// Stream a text corpus at `corpus_path` from disk to build (or reuse from `cfg.tokenizer_path`)
/// a [`ByteBpeTokenizer`] and write a `ferrum-tokens` GGUF at `token_file_path` without holding
/// the full text or token array in RAM.
pub fn stream_text_to_token_file(
    corpus_path: &Path,
    token_file_path: &Path,
    cfg: &TransformerConfig,
) -> Result<(TokenFile, ByteBpeTokenizer)> {
    if cfg.vocab_size <= BASE_VOCAB {
        return Err(InferError::DimMismatch(format!(
            "disk-streamed training requires a BPE vocab_size >= {} (got {})",
            BASE_VOCAB + 1,
            cfg.vocab_size
        )));
    }
    let tok_path = Path::new(&cfg.tokenizer_path);
    let tok = if !cfg.tokenizer_path.is_empty() && tok_path.exists() {
        vprintln!("[slm::train_disk] reusing tokenizer {}", tok_path.display());
        ByteBpeTokenizer::from_gguf_bytes(&std::fs::read(tok_path)?)?
    } else {
        let tok = ByteBpeTokenizer::train_from_file(corpus_path, cfg.vocab_size)?;
        if !cfg.tokenizer_path.is_empty() {
            if let Some(parent) = tok_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            crate::fs_atomic::atomic_write(&cfg.tokenizer_path, &tok.to_gguf_bytes())?;
        }
        tok
    };
    let meta = TokenFileMeta {
        vocab_size: tok.vocab_size(),
        eos_id: tok.eos_id().map(|e| e as u32),
        tokenizer_sha256: "streamed".into(),
    };
    let out_str = token_file_path.to_string_lossy();
    let file = std::fs::File::open(corpus_path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    write_token_file(&out_str, &meta, |sink| {
        encode_reader_docs(reader, &tok, |ids| sink.push(ids))
    })?;
    let tokens = TokenFile::open(&out_str)?;
    if tokens.len() < cfg.context_len + 1 {
        return Err(InferError::DimMismatch(
            "BPE-tokenized corpus must be longer than the context window".into(),
        ));
    }
    Ok((tokens, tok))
}

impl GenerativeSLM {
    /// Train a causal BPE Transformer by streaming `corpus_path` directly from disk into a
    /// temporary [`TokenFile`] (`threads`: `0` = auto, `1` = serial). Produces bit-identical
    /// weights to [`GenerativeSLM::train_transformer_config_threaded`] on the same text and seed
    /// while keeping memory bounded regardless of corpus size.
    pub fn train_transformer_from_path<F>(
        corpus_path: &Path,
        cfg: &TransformerConfig,
        threads: usize,
        rng: &mut Rng,
        progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        let tmp = TempTokenFile::new(corpus_path);
        let (mut tokens, tok) = stream_text_to_token_file(corpus_path, tmp.path(), cfg)?;
        Self::train_transformer_tokens(&mut tokens, &tok, cfg, threads, rng, progress_callback)
    }

    /// Validated variant of [`GenerativeSLM::train_transformer_from_path`], holding out the tail
    /// `val.val_fraction` of the streamed [`TokenFile`] for validation and early stopping.
    pub fn train_transformer_from_path_validated<F>(
        corpus_path: &Path,
        cfg: &TransformerConfig,
        threads: usize,
        val: &ValidationConfig,
        rng: &mut Rng,
        progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(&ValidationProgress),
    {
        let tmp = TempTokenFile::new(corpus_path);
        let (mut tokens, tok) = stream_text_to_token_file(corpus_path, tmp.path(), cfg)?;
        Self::train_transformer_tokens_validated(
            &mut tokens,
            &tok,
            cfg,
            threads,
            val,
            rng,
            progress_callback,
        )
    }
}
