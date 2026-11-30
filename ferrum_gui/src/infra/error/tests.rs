use super::*;

#[test]
fn every_code_has_a_hint_and_classify_only_answers_known_codes() {
    let mut seen = std::collections::HashSet::new();
    for (code, hint) in CODES {
        assert!(seen.insert(code), "duplicate {code}");
        assert!(hint.len() > 20 && hint.ends_with('.'), "{code}: {hint}");
    }
    for m in [
        "",
        "x",
        "cancelled",
        "does not exist",
        "download failed: x",
        "nothing like this",
    ] {
        assert!(seen.contains(classify(m)), "{m}");
    }
}

/// Real messages from the backend, one or more per code.
#[test]
fn classifies_the_messages_the_backend_produces() {
    for (msg, code) in [
        ("export cancelled; no file was written", "cancelled"),
        ("cancelled before any text was produced", "cancelled"),
        ("training is already running", "busy"),
        ("a GGUF run is already running", "busy"),
        ("task error: panicked", "internal"),
        ("estimated resident memory (3.10 GB) exceeds 90% of available (2.00 GB) — choose a smaller quant", "memory"),
        ("training would need about 20.0 GB (weights) but only 4.0 GB may be used; lower --batch", "memory"),
        ("This run needs about 5 GB but the engine allows 3 GB", "memory"),
        ("model path: /nope/x.gguf does not exist", "not_found"),
        ("cannot open /x.gguf: No such file or directory (os error 2)", "not_found"),
        ("file path: /dev/zero is a device or system path and is not allowed", "path"),
        ("model path: /tmp is a directory, expected a file", "path"),
        ("output file path: please provide a path", "path"),
        ("download failed: Connection Failed: timed out", "network"),
        ("Kaggle needs credentials: set KAGGLE_USERNAME", "network"),
        ("URL must start with http:// or https://", "invalid"),
        ("epochs must be ≥ 1", "invalid"),
        ("quant must be int4 | int8 | f32 (got 'x')", "invalid"),
        ("corpus /c.txt is empty", "invalid"),
        ("unknown dataset id 'zz'", "invalid"),
        ("not a valid model: old Ferrum .bin (FINF) model", "model"),
        ("cannot load model: tensor missing", "model"),
        ("this GGUF has no tokenizer; text fine-tuning needs one", "model"),
        ("cannot write /out/m.gguf: Permission denied", "io"),
        ("cannot read corpus /c.txt: invalid data", "io"),
        ("something odd happened", "error"),
    ] {
        assert_eq!(classify(msg), code, "{msg}");
    }
}

#[test]
fn serializes_as_code_message_hint_and_reads_as_its_message() {
    let e = CmdError::from("model path: /x does not exist");
    assert_eq!(
        serde_json::to_value(&e).unwrap(),
        serde_json::json!({
            "code": "not_found",
            "message": "model path: /x does not exist",
            "hint": "Check the path, or use Browse to pick the file."
        })
    );
    assert!(e.contains("does not exist"));
    assert_eq!(e.to_string(), "model path: /x does not exist");
    assert_eq!(CmdError::from("x").code, "error");
    let err = tauri::async_runtime::block_on(blocking::<(), _>(|| panic!("boom"))).unwrap_err();
    assert_eq!(err.code, "internal");
}
