use super::*;

#[test]
fn config_reads_flags_and_defaults() {
    let spec = spec_for("train").unwrap();
    let d = TransformerConfig::default();
    let a = Args::parse(&s(&[]), spec).unwrap();
    let c = a.config();
    assert_eq!(c.context_len, d.context_len);
    assert!(c.qat && !c.cosine_lr && !c.weight_tying && !c.resume);
    assert_eq!(c.max_tokens, 0);
    assert_eq!(c.checkpoint_path, "");

    let a = Args::parse(
        &s(&[
            "--context",
            "8",
            "--tokens",
            "5e7",
            "--no-qat",
            "--cosine",
            "--tie",
            "--checkpoint",
            "a.fckp",
        ]),
        spec,
    )
    .unwrap();
    let c = a.config();
    assert_eq!(c.context_len, 8);
    assert_eq!(c.max_tokens, 50_000_000);
    assert!(!c.qat && c.cosine_lr && c.weight_tying && !c.resume);
    assert_eq!(c.checkpoint_path, "a.fckp");
}

#[test]
fn resume_wins_over_checkpoint_and_sets_resume() {
    let spec = spec_for("train").unwrap();
    let a = Args::parse(&s(&["--checkpoint", "a", "--resume", "b"]), spec).unwrap();
    let c = a.config();
    assert_eq!(c.checkpoint_path, "b");
    assert!(c.resume);
}

#[test]
fn verbose_means_progress_lines_for_train_and_run_and_internals_elsewhere() {
    let train = spec_for("train").unwrap();
    let plain = Args::parse(&s(&[]), train).unwrap();
    let v = Args::parse(&s(&["-v"]), train).unwrap();
    let dbg = Args::parse(&s(&["--debug"]), train).unwrap();
    assert_eq!(plain.config().log_every_steps, 0);
    assert_eq!(v.config().log_every_steps, 10);
    for cmd in ["train", "run"] {
        assert!(!engine_debug(cmd, &plain), "{cmd}");
        assert!(!engine_debug(cmd, &v), "{cmd} -v is progress only");
        assert!(engine_debug(cmd, &dbg), "{cmd} --debug");
    }
    for cmd in ["generate", "run-gguf", "info", "eval"] {
        assert!(!engine_debug(cmd, &plain), "{cmd}");
        assert!(engine_debug(cmd, &v), "{cmd} -v keeps the old meaning");
    }
}

#[test]
fn tokenizer_reuse_is_flagged_only_with_val_and_an_existing_file() {
    let spec = spec_for("train").unwrap();
    let dir = std::env::temp_dir().join(format!("ferrum_tokreuse_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tok = dir.join("t.gguf");
    let tok_s = tok.to_str().unwrap().to_string();
    let missing = dir.join("nope.gguf").to_str().unwrap().to_string();
    let _ = std::fs::remove_file(&tok);
    let parse = |a: &[&str]| Args::parse(&s(a), spec).unwrap();
    let no_val = parse(&["--tokenizer", &tok_s]);
    let no_tok = parse(&["--val", "0.1"]);
    let absent = parse(&["--val", "0.1", "--tokenizer", &missing]);
    std::fs::write(&tok, b"x").unwrap();
    let both = parse(&["--val", "0.1", "--tokenizer", &tok_s]);
    assert_eq!(reused_tokenizer_with_val(&no_val), None);
    assert_eq!(reused_tokenizer_with_val(&no_tok), None);
    assert_eq!(reused_tokenizer_with_val(&absent), None);
    assert_eq!(reused_tokenizer_with_val(&both), Some(tok_s.as_str()));
}
