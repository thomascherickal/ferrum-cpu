use super::*;

#[test]
fn prepare_rejects_unknown_and_malformed_flags() {
    let e = Args::parse_for("prepare", &s(&["--inptu", "x"]), PREPARE_FLAGS)
        .err()
        .unwrap();
    assert!(e.contains("unknown flag --inptu"), "{e}");
    let e = Args::parse_for("prepare", &s(&["--val-frac", "abc"]), PREPARE_FLAGS)
        .err()
        .unwrap();
    assert!(e.contains("--val-frac"), "{e}");
    let e = Args::parse_for("prepare", &s(&["--out"]), PREPARE_FLAGS)
        .err()
        .unwrap();
    assert!(e.contains("--out needs a value"), "{e}");
}

#[test]
fn eval_takes_only_json() {
    let a = Args::parse_for(
        "eval",
        &s(&["m.gguf", "t.txt", "--json", "o.json"]),
        EVAL_FLAGS,
    )
    .unwrap();
    assert_eq!(a.value("json"), Some("o.json"));
    assert_eq!(a.positional, vec!["m.gguf", "t.txt"]);
    assert!(Args::parse_for("eval", &s(&["--epochs", "1"]), EVAL_FLAGS).is_err());
}

#[test]
fn spec_for_known_commands_and_aliases() {
    for c in [
        "train",
        "run",
        "generate",
        "gen",
        "run-gguf",
        "gguf",
        "finetune-gguf",
        "finetune",
        "export-gguf",
        "export",
        "export-ollama",
        "export-lmstudio",
        "prepare",
        "eval",
        "info",
    ] {
        assert!(spec_for(c).is_some(), "{c}");
    }
    for c in ["", "help", "-h", "bogus", "TRAIN"] {
        assert!(spec_for(c).is_none(), "{c}");
    }
    assert_eq!(spec_for("eval").unwrap().len(), EVAL_FLAGS.len());
    assert!(spec_for("eval").unwrap().iter().any(|(n, _)| *n == "json"));
    assert!(spec_for("info").unwrap().is_empty());
    assert_eq!(
        spec_for("gen").unwrap().len(),
        spec_for("generate").unwrap().len()
    );
}

#[test]
fn run_accepts_train_and_generate_flags_but_not_gguf_ones() {
    let spec = spec_for("run").unwrap();
    for f in TRAIN_FLAGS.iter().chain(GENERATE_FLAGS) {
        assert!(spec.iter().any(|(n, _)| *n == f.0), "{}", f.0);
    }
    assert!(!spec.iter().any(|(n, _)| *n == "ids" || *n == "raw"));
    assert_eq!(spec.len(), run_flags().len());
}
