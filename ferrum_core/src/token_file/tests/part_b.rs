use super::*;

#[test]
fn other_gguf_kinds_and_bad_metadata_are_rejected() {
    let path = scratch("arch");
    let put = |b: GgufBuilder| std::fs::write(&path, b.into_bytes()).unwrap();
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("gpt2".into()));
    put(b);
    let e = TokenFile::open(&path).unwrap_err().to_string();
    assert!(e.contains("not a ferrum-tokens file"), "{e}");

    // token_count says 5, the tensor holds 6.
    let ok = |count: u64, dims: u64, vocab: u32| {
        let mut b = GgufBuilder::new();
        b.meta(
            "general.architecture",
            MetaValue::String(TOKEN_FILE_ARCH.into()),
        )
        .meta("ferrum.tokens.version", MetaValue::U32(1))
        .meta("ferrum.tokens.vocab_size", MetaValue::U32(vocab))
        .meta("ferrum.tokens.token_count", MetaValue::U64(count))
        .meta("ferrum.tokens.document_count", MetaValue::U64(1))
        .meta(
            "ferrum.tokens.tokenizer_sha256",
            MetaValue::String("x".into()),
        );
        b.tensor(
            "tokens",
            &[dims],
            crate::gguf::GGML_I16,
            vec![0; dims as usize * 2],
        );
        b
    };
    put(ok(6, 6, 300));
    TokenFile::open(&path).unwrap();
    put(ok(5, 6, 300));
    assert!(TokenFile::open(&path)
        .unwrap_err()
        .to_string()
        .contains("must be 1-D [5]"));
    put(ok(6, 6, 0));
    assert!(TokenFile::open(&path)
        .unwrap_err()
        .to_string()
        .contains("vocab_size"));
    // I16 data for a vocabulary that needs I32.
    put(ok(6, 6, 40_000));
    assert!(TokenFile::open(&path).is_err());
    // Missing metadata key.
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String(TOKEN_FILE_ARCH.into()),
    );
    put(b);
    assert!(TokenFile::open(&path)
        .unwrap_err()
        .to_string()
        .contains("missing"));
    // An I32 tensor of the right type is also fine when the vocabulary is large.
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String(TOKEN_FILE_ARCH.into()),
    )
    .meta("ferrum.tokens.version", MetaValue::U32(1))
    .meta("ferrum.tokens.vocab_size", MetaValue::U32(40_000))
    .meta("ferrum.tokens.token_count", MetaValue::U64(2))
    .meta("ferrum.tokens.document_count", MetaValue::U64(1))
    .meta(
        "ferrum.tokens.tokenizer_sha256",
        MetaValue::String("x".into()),
    );
    b.tensor("tokens", &[2], GGML_I32, vec![0; 8]);
    put(b);
    TokenFile::open(&path).unwrap();
}
