use super::*;

#[test]
fn nonsense_training_hyperparameters_fail_before_training_starts() {
    let c = corpus();
    let m = std::env::temp_dir().join(format!("ferrum_strict_hp_{}.gguf", std::process::id()));
    let _ = std::fs::remove_file(&m);
    for (extra, want) in [
        (vec!["--dropout", "5"], "--dropout must be"),
        (vec!["--dropout", "nan"], "--dropout must be"),
        (vec!["--weight_decay", "-1"], "--weight_decay must be"),
        (vec!["--clip", "nan"], "--clip must be"),
        (vec!["--tokens", "inf"], "--tokens must be"),
        (vec!["--tokens", "-5"], "--tokens must be"),
        (vec!["--embed", "0", "--heads", "1"], "must be > 0"),
        (vec!["--hidden", "0"], "must be > 0"),
        (
            vec!["--embed", "100000000", "--heads", "1", "--hidden", "1"],
            "model too large",
        ),
    ] {
        let mut args = vec!["train", c.to_str().unwrap(), m.to_str().unwrap(), "--force"];
        args.extend(["--vocab", "300"]);
        args.extend(&extra);
        let (code, text) = run(&args);
        assert_eq!(code, 1, "{extra:?}: {text}");
        assert!(text.contains(want), "{extra:?}: {text}");
        assert!(!m.exists(), "{extra:?} must not save a model");
    }
    // finetune validates its hyperparameters before opening the (missing) model.
    for (extra, want) in [
        (vec!["--dropout", "1"], "--dropout must be"),
        (vec!["--clip", "-1"], "--clip must be"),
        (vec!["--lr", "0"], "--lr must be"),
    ] {
        let mut args = vec!["finetune-gguf", "/nope.gguf", "c.txt", "o.flck"];
        args.extend(&extra);
        let (code, text) = run(&args);
        assert_eq!(code, 1, "{extra:?}: {text}");
        assert!(text.contains(want), "{extra:?}: {text}");
    }
}

#[test]
fn closed_stdout_exits_quietly_instead_of_panicking() {
    use std::process::Stdio;
    let c = corpus();
    let model = c.with_file_name("pipe.gguf");
    let mut child = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(["train", c.to_str().unwrap(), model.to_str().unwrap()])
        .args([
            "--epochs",
            "2",
            "--context",
            "8",
            "--embed",
            "16",
            "--heads",
            "2",
        ])
        .args(["--blocks", "1", "--hidden", "32"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take()); // like `| head -1` after the first line
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !err.contains("panicked") && !err.contains("Broken pipe"),
        "{err}"
    );
    assert_eq!(out.status.code(), Some(0), "{err}");
}
