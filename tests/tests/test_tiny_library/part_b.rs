use super::*;

#[test]
fn checkpoint_resume_at_an_epoch_boundary_equals_uninterrupted_training() {
    let t = Tmp::new("resume");
    let whole = train(&cfg(4), 7);

    // One epoch, checkpoint written at the end; then continue to four epochs from it.
    let first = TransformerConfig {
        checkpoint_path: t.s("run.fckp"),
        ..cfg(1)
    };
    train(&first, 7);
    assert!(std::fs::metadata(t.s("run.fckp")).unwrap().len() > 0);
    let resumed_cfg = TransformerConfig {
        resume: true,
        checkpoint_path: t.s("run.fckp"),
        ..cfg(4)
    };
    // The seed argument is ignored on resume: the checkpoint carries the RNG state.
    let resumed = train(&resumed_cfg, 12345);

    assert_eq!(whole.to_bytes().unwrap(), resumed.to_bytes().unwrap());
    assert_eq!(fingerprint(&whole), fingerprint(&resumed));
}

#[test]
fn resume_mid_epoch_is_bit_identical() {
    let t = Tmp::new("resume_mid");
    for threads in [1, 2] {
        let (full, resumed) = uninterrupted_and_resumed(&t, &cfg(4), threads, None);
        assert!(full == resumed, "threads {threads}: resumed model differs");
    }
}

#[test]
fn resume_mid_epoch_is_bit_identical_from_token_file() {
    let t = Tmp::new("resume_mid_tok");
    let tok = ByteBpeTokenizer::train_with_docs(&corpus(), 280).unwrap();
    std::fs::write(t.s("tok.gguf"), tok.to_gguf_bytes()).unwrap();
    let ids: Vec<u32> = tok
        .encode_docs(&corpus())
        .iter()
        .map(|&i| i as u32)
        .collect();
    let meta = TokenFileMeta {
        vocab_size: tok.vocab_size(),
        eos_id: tok.eos_id().map(|e| e as u32),
        tokenizer_sha256: "test".into(),
    };
    write_token_file(&t.s("t.tok.gguf"), &meta, |s| s.push(&ids)).unwrap();
    // In memory with the same tokenizer file the ids are the same, so the models must be too.
    let base = TransformerConfig {
        tokenizer_path: t.s("tok.gguf"),
        ..cfg(4)
    };
    let path = t.s("t.tok.gguf");
    for threads in [1, 2] {
        let (in_memory, _) = train_on(&base, threads, None);
        let (full, resumed) = uninterrupted_and_resumed(&t, &base, threads, Some((&tok, &path)));
        assert!(
            full == in_memory,
            "threads {threads}: token file differs from in memory"
        );
        assert!(full == resumed, "threads {threads}: resumed model differs");
    }
}
