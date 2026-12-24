use super::*;

/// Regression (M14): the old code used `tok.bos()`, which prepended BOS even when the
/// GGUF says `add_bos_token = false`; the CLI uses `prefix_bos()`.
#[test]
fn corpus_tokens_follow_add_bos_token_like_the_cli() {
    let tk = |flag: Option<bool>| {
        let t = crate::test_support::Tiny {
            add_bos: flag,
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!(
            "ferrum_gui_bos_{}_{:?}.gguf",
            std::process::id(),
            flag
        ));
        std::fs::write(&path, t.build()).unwrap();
        let g = Gguf::open(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        GgufTokenizer::from_gguf(&g).unwrap()
    };
    let off = tk(Some(false));
    assert_eq!(off.bos(), Some(0));
    assert_eq!(corpus_tokens(&off, "hi"), off.encode("hi"));
    let on = tk(Some(true));
    assert_eq!(corpus_tokens(&on, "hi")[0], 0);
    assert_eq!(corpus_tokens(&on, "hi").len(), on.encode("hi").len() + 1);
}

#[test]
fn write_atomic_replaces_and_never_leaves_a_temp_file() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_atomic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("c.flck").to_string_lossy().into_owned();
    write_atomic(&f, b"one").unwrap();
    write_atomic(&f, b"two!").unwrap();
    assert_eq!(std::fs::read(&f).unwrap(), b"two!");
    assert!(!std::path::Path::new(&format!("{f}.tmp")).exists());
    // A directory squatting on the temp name makes the write fail; the old file survives.
    std::fs::create_dir(format!("{f}.tmp")).unwrap();
    assert!(write_atomic(&f, b"three").is_err());
    assert_eq!(std::fs::read(&f).unwrap(), b"two!");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_finetune_trims_resume_path() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_fttrim_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf");
    let corpus = dir.join("c.txt");
    let ckpt = dir.join("r.flck");
    for f in [&model, &corpus, &ckpt] {
        std::fs::write(f, b"x").unwrap();
    }
    let p = FinetuneParams {
        model_path: model.to_string_lossy().into_owned(),
        corpus_path: corpus.to_string_lossy().into_owned(),
        out_path: dir.join("out.flck").to_string_lossy().into_owned(),
        epochs: 1,
        lr: 1e-4,
        batch_size: 1,
        seq_len: 8,
        warmup: 0,
        clip: 0.0,
        weight_decay: 0.0,
        dropout: 0.0,
        qat: false,
        seed: 1,
        threads: 1,
        resume: Some(format!("  {}  ", ckpt.display())),
        force: false,
        verbose: false,
        max_seconds: None,
        sample: false,
        temp: 0.8,
        sample_tokens: 8,
    };
    let jobs = crate::infra::jobs::Jobs::default();
    let guard = jobs.start(Job::Finetune).unwrap();
    assert!(validate_finetune(&p, &guard).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}
