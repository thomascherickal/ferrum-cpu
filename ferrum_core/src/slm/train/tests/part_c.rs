use super::*;

#[test]
fn legacy_positional_trainer_also_uses_doc_aware_tokenization() {
    // tokenize_for_lm (positional train_transformer API) path.
    let corpus = "the cat sat.<|endoftext|>the dog ran.<|endoftext|>".repeat(30);
    let tc = tokenize_for_lm(&corpus, 8, 280).unwrap();
    let tok = ByteBpeTokenizer::from_state(&tc.tokenizer_state).unwrap();
    let eos = tok.eos_id().unwrap();
    assert_eq!(tc.tokens.iter().filter(|&&t| t as usize == eos).count(), 60);
    // Char-level corpora are untouched by document handling.
    let c = tokenize_for_lm("abcabcabcabc", 4, 0).unwrap();
    assert!(c.tokenizer_state.is_empty());
}

#[test]
fn tokenizer_path_is_created_then_reused_and_short_corpus_errors() {
    let dir = std::env::temp_dir().join(format!("ferrum_tokpath_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("tok.gguf");
    let corpus = "the cat sat.<|endoftext|>the dog ran.<|endoftext|>".repeat(30);
    let cfg = TransformerConfig {
        context_len: 8,
        vocab_size: 280,
        tokenizer_path: path.to_str().unwrap().into(),
        ..TransformerConfig::default()
    };
    let first = tokenize_for_lm_cfg(&corpus, &cfg).unwrap();
    assert!(path.exists(), "tokenizer file created (with parent dirs)");
    // Second call reuses the saved tokenizer: identical result.
    let again = tokenize_for_lm_cfg(&corpus, &cfg).unwrap();
    assert_eq!(first.tokens, again.tokens);
    assert_eq!(first.tokenizer_state, again.tokenizer_state);
    // The saved file is a GGUF container, not the old text form.
    assert_eq!(&std::fs::read(&path).unwrap()[..4], b"GGUF");
    // An old text-form tokenizer file is a clear error, not silent retraining.
    let old = dir.join("old.gguf");
    std::fs::write(&old, "256,257;258,259").unwrap();
    let old_cfg = TransformerConfig {
        tokenizer_path: old.to_str().unwrap().into(),
        ..cfg.clone()
    };
    let err = tokenize_for_lm_cfg(&corpus, &old_cfg)
        .err()
        .expect("old text tokenizer must be rejected")
        .to_string();
    assert!(err.contains("old tokenizer file (pre-GGUF)"), "{err}");
    // The old file is left untouched.
    assert_eq!(std::fs::read(&old).unwrap(), b"256,257;258,259");
    // A bare file name has no parent component to create.
    let bare_cfg = TransformerConfig {
        tokenizer_path: dir.join("bare.gguf").to_str().unwrap().into(),
        ..cfg.clone()
    };
    assert!(tokenize_for_lm_cfg(&corpus, &bare_cfg).is_ok());
    // Corpus no longer than the context window is rejected.
    let tiny = TransformerConfig {
        context_len: 10_000,
        ..cfg.clone()
    };
    let err = tokenize_for_lm_cfg(&corpus, &tiny)
        .err()
        .expect("short corpus must be rejected")
        .to_string();
    assert!(err.contains("longer than the context window"), "{err}");
    // Char-level / no path falls through to tokenize_for_lm.
    let no_path = TransformerConfig {
        tokenizer_path: String::new(),
        ..cfg
    };
    assert!(!tokenize_for_lm_cfg(&corpus, &no_path)
        .unwrap()
        .tokenizer_state
        .is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
