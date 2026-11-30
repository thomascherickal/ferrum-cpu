use super::*;

#[test]
fn ferrum_models_take_the_old_path_and_imported_ones_the_new() {
    let bpe = TempFile::new("bpe.gguf", &model(270).to_bytes_quantized().unwrap());
    let chr = TempFile::new("chr.gguf", &model(0).to_bytes_quantized().unwrap());
    let lla = TempFile::new("llama.gguf", &llama::tiny_llama(&[]));
    let qwen = TempFile::new(
        "qwen.gguf",
        &llama::tiny_llama(&[("general.architecture", MetaValue::String("qwen2".into()))]),
    );
    for (f, want) in [
        (&bpe, "ferrum"),
        (&chr, "ferrum"),
        (&lla, "imported"),
        (&qwen, "imported"),
    ] {
        let opened = open(f.path(), None, false, None).unwrap();
        assert_eq!(kind(&opened), want, "{}", f.path());
        let (_, info) = load(opened).unwrap();
        assert!(info.params > 0);
    }
    // The Ferrum path holds the very bytes of the file.
    if let ModelFile::Ferrum(b) = open(bpe.path(), None, false, None).unwrap() {
        assert_eq!(b, std::fs::read(bpe.path()).unwrap());
    }
}

#[test]
fn unsupported_architectures_and_missing_tokenizers_are_refused_by_name() {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("mamba".into()));
    let f = TempFile::new("mamba.gguf", &b.into_bytes());
    let e = open(f.path(), None, false, None).err().unwrap();
    assert!(
        e.contains("architecture 'mamba' is not supported") && e.contains("llama / qwen2"),
        "{e}"
    );
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    let f = TempFile::new("notok.gguf", &b.into_bytes());
    let e = open(f.path(), None, false, None).err().unwrap();
    assert!(e.contains("has no tokenizer"), "{e}");
}

#[test]
fn missing_and_non_gguf_files_keep_the_old_errors() {
    let e = open("/nonexistent/m.gguf", None, false, None)
        .err()
        .unwrap();
    assert!(e.starts_with("cannot read /nonexistent/m.gguf"), "{e}");
    let f = TempFile::new("junk.gguf", b"not a model file");
    let e = load(open(f.path(), None, false, None).unwrap())
        .err()
        .unwrap();
    assert!(!e.is_empty());
}

#[test]
fn the_ram_guard_refuses_over_90_percent_unless_forced_or_unknown() {
    let f = TempFile::new("guard.gguf", &llama::tiny_llama(&[]));
    let g = Gguf::open(f.path()).unwrap();
    let (f32_est, int4_est) = (
        resident_bytes(&g, None),
        resident_bytes(&g, Some(QKind::Int4)),
    );
    assert!(int4_est < f32_est);
    // Just enough RAM for int4 but not for f32.
    let avail = Some(int4_est * 10 / 9 + 1);
    let e = open(f.path(), None, false, avail).err().unwrap();
    assert!(
        e.starts_with("estimated resident memory (")
            && e.ends_with("try a smaller --quant, or pass --force to attempt it anyway."),
        "{e}"
    );
    assert!(open(f.path(), Some(QKind::Int4), false, avail).is_ok());
    assert!(open(f.path(), None, true, avail).is_ok(), "--force");
    assert!(open(f.path(), None, false, None).is_ok(), "unknown RAM");
    // Ferrum's own models are never guarded (and ignore the precision).
    let m = TempFile::new("own.gguf", &model(0).to_bytes_quantized().unwrap());
    assert!(open(m.path(), Some(QKind::Int4), false, Some(1)).is_ok());
}

#[test]
fn imported_files_are_hashed_whole() {
    let bytes = llama::tiny_llama(&[]);
    let f = TempFile::new("hash.gguf", &bytes);
    let want: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(sha256_file(f.path()).unwrap(), want);
    if let ModelFile::Imported { sha256, prec, .. } = open(f.path(), None, false, None).unwrap() {
        assert_eq!((sha256, prec), (want, None));
    }
}
