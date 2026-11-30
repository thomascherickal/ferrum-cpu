use super::*;

#[test]
fn stream_text_to_token_file_handles_large_chunks_and_errors() {
    let f = DiskFixture::new("large_and_err");
    // Write > 64 KiB corpus so buffer-flush boundary in encode_reader_docs is exercised.
    let big_corpus = format!(
        "{}\n{}",
        "the cat sat on the mat and jumped over the moon.\n".repeat(1600),
        "final line without trailing newline"
    );
    let big_path = f.dir.join("big.txt");
    std::fs::write(&big_path, &big_corpus).unwrap();
    let tok_file = f.dir.join("big.tok.gguf");
    let (tf, tok) = stream_text_to_token_file(&big_path, &tok_file, &cfg()).unwrap();
    assert_eq!(tf.len(), tok.encode_docs(&big_corpus).len());

    // Error: vocab_size <= 256
    let bad_vocab = TransformerConfig {
        vocab_size: 0,
        ..cfg()
    };
    assert!(stream_text_to_token_file(&f.corpus_path, &tok_file, &bad_vocab).is_err());

    // Error: corpus too short for context window
    let short_path = f.dir.join("short.txt");
    std::fs::write(&short_path, "hi").unwrap();
    let long_ctx = TransformerConfig {
        context_len: 64,
        ..cfg()
    };
    assert!(stream_text_to_token_file(&short_path, &tok_file, &long_ctx).is_err());

    // Error: nonexistent file
    assert!(GenerativeSLM::train_transformer_from_path(
        &f.dir.join("missing.txt"),
        &cfg(),
        1,
        &mut Rng::new(1),
        ignore_progress,
    )
    .is_err());
    assert!(GenerativeSLM::train_transformer_from_path_validated(
        &f.dir.join("missing.txt"),
        &cfg(),
        1,
        &ValidationConfig {
            val_fraction: 0.2,
            patience: 0
        },
        &mut Rng::new(1),
        ignore_validation,
    )
    .is_err());
}
