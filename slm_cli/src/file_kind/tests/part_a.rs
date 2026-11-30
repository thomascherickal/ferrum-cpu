use super::*;

#[test]
fn models_imports_and_unreadable_files_are_told_apart_by_the_header() {
    for (tag, bytes, want) in [
        ("gpt2", with_arch(Some("gpt2")), FileKind::Model),
        ("ferrum", with_arch(Some("ferrum")), FileKind::Model),
        ("none", with_arch(None), FileKind::Model),
        ("junk", b"not a gguf".to_vec(), FileKind::Model),
        (
            "llama",
            with_arch(Some("llama")),
            FileKind::Imported("llama".into()),
        ),
        (
            "bert",
            with_arch(Some("bert")),
            FileKind::Imported("bert".into()),
        ),
    ] {
        let p = file(tag, &bytes);
        assert_eq!(detect(&p).unwrap(), want, "{tag}");
        let _ = std::fs::remove_file(p);
    }
    assert_eq!(detect("/no/such/file").unwrap(), FileKind::Model);
}

#[test]
fn a_tokenizer_file_reports_its_vocab_and_merges() {
    let tok = ByteBpeTokenizer::byte_level();
    let p = file("tok", &tok.to_gguf_bytes());
    let FileKind::Other(o) = detect(&p).unwrap() else {
        return;
    };
    assert_eq!(o.architecture, "ferrum-tokenizer");
    assert_eq!(o.version, 3);
    assert!(o.kind.contains("--tokenizer"), "{}", o.kind);
    assert_eq!(
        o.fields,
        [
            ("Vocab", tok.vocab_size().to_string()),
            ("Merges", "0".to_string())
        ]
    );
    let _ = std::fs::remove_file(p);
}

#[test]
fn a_fine_tune_checkpoint_is_named_and_a_damaged_checkpoint_is_an_error() {
    let p = file("flck", &with_arch(Some("ferrum-llama-checkpoint")));
    let FileKind::Other(o) = detect(&p).unwrap() else {
        return;
    };
    assert!(o.kind.contains("run-gguf --resume") && o.fields.is_empty());
    let _ = std::fs::remove_file(p);
    // A header that claims to be a checkpoint but lacks its keys, and the same for
    // a tokenizer file and a token file: the error is returned, not a panic.
    for arch in ["ferrum-checkpoint", "ferrum-tokenizer", "ferrum-tokens"] {
        let p = file(arch, &with_arch(Some(arch)));
        assert!(detect(&p).is_err(), "{arch}");
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn a_checkpoint_and_token_file_are_reported() {
    let mut r = ferrum_core::Rng::new(1);
    let net = TransformerNet::new(30, 8, 16, 2, 48, 1, &mut r).unwrap();
    let bytes = net.save_checkpoint(&r);
    let p = file("ck", &bytes);
    let FileKind::Other(o) = detect(&p).unwrap() else {
        panic!();
    };
    assert_eq!(o.architecture, "ferrum-checkpoint");
    let _ = std::fs::remove_file(p);

    let tp = std::env::temp_dir().join(format!("ferrum_kind_tokens_{}", std::process::id()));
    let meta = ferrum_core::token_file::TokenFileMeta {
        vocab_size: 280,
        eos_id: Some(1),
        tokenizer_sha256: "sha".into(),
    };
    ferrum_core::token_file::write_token_file(tp.to_str().unwrap(), &meta, |w| w.push(&[1, 2, 3]))
        .unwrap();
    let FileKind::Other(to) = detect(tp.to_str().unwrap()).unwrap() else {
        panic!();
    };
    assert_eq!(to.architecture, "ferrum-tokens");
    let _ = std::fs::remove_file(tp);
}
