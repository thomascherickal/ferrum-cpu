use super::*;

#[test]
fn help_variants_print_usage_and_succeed() {
    for h in ["help", "-h", "--help"] {
        let (code, text) = run(&[h]);
        assert_eq!(code, 0, "{h}: {text}");
        assert!(text.contains("USAGE"), "{h}: {text}");
    }
}

#[test]
fn valid_flags_pass_the_parser_and_reach_the_command() {
    // Parses fine, then fails later on the missing model file (not the parser).
    let (code, text) = run(&[
        "generate",
        "/nonexistent/m.gguf",
        "hi",
        "--temp",
        "-1",
        "-v",
    ]);
    assert_eq!(code, 1, "{text}");
    assert!(!text.contains("unknown flag"), "{text}");
    assert!(!text.contains("needs a value"), "{text}");
}

#[test]
fn aliases_use_their_commands_flag_table() {
    // `gguf` accepts --rep; `gen` rejects it (--top-k is shared with generate now).
    let (_, text) = run(&["gguf", "/nonexistent.gguf", "--rep", "3"]);
    assert!(!text.contains("unknown flag"), "{text}");
    let (code, text) = run(&["gen", "m.gguf", "hi", "--rep", "3"]);
    assert_eq!(code, 1);
    assert!(text.contains("unknown flag --rep for 'gen'"), "{text}");
}

#[test]
fn eval_and_info_dispatch_past_the_parser() {
    for args in [
        ["eval", "/nonexistent/m.gguf", "/nonexistent/t.txt"],
        ["info", "/nonexistent/m.gguf", "-v"],
    ] {
        let (code, text) = run(&args);
        assert_eq!(code, 1, "{text}");
        assert!(!text.contains("unknown"), "{text}");
    }
}

#[test]
fn info_reports_gguf_format_and_rejects_non_gguf() {
    let dir = std::env::temp_dir().join(format!("ferrum_cli_info_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let corpus_path = dir.join("c.txt");
    std::fs::write(&corpus_path, "abc abc abc\n".repeat(50)).unwrap();
    let model = dir.join("m.gguf");
    let (code, text) = run(&[
        "train",
        corpus_path.to_str().unwrap(),
        model.to_str().unwrap(),
        "--epochs",
        "1",
        "--context",
        "8",
        "--embed",
        "16",
        "--heads",
        "2",
        "--blocks",
        "1",
        "--hidden",
        "32",
    ]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("(int8 GGUF)"), "{text}");
    let (code, text) = run(&["info", model.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("Format    : GGUF v3 (gpt2, int8)"), "{text}");

    let junk = dir.join("junk.gguf");
    std::fs::write(&junk, b"FINF\x05\x00\x00\x00").unwrap();
    let (code, text) = run(&["info", junk.to_str().unwrap()]);
    assert_ne!(code, 0);
    assert!(text.contains("old Ferrum .bin (FINF) model"), "{text}");
    let (code, text) = run(&["info"]);
    assert_ne!(code, 0);
    assert!(
        text.contains("usage: train_transformer info <model.gguf>"),
        "{text}"
    );
}
