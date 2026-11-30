use super::*;

#[test]
fn val_with_an_existing_tokenizer_file_prints_a_leak_note() {
    let tok = scratch().join("reuse_tok.gguf");
    let tok_s = tok.to_str().unwrap();
    let _ = std::fs::remove_file(&tok);
    // The tokenizer is created by the first run: nothing to warn about yet.
    let (_, o) = train_with(
        "tok1",
        &["--epochs", "1", "--val", "0.1", "--tokenizer", tok_s],
    );
    assert!(
        !stdout_of(&o).contains("note: reusing"),
        "{}",
        stdout_of(&o)
    );
    assert!(tok.exists());
    let (_, o) = train_with(
        "tok2",
        &["--epochs", "1", "--val", "0.1", "--tokenizer", tok_s],
    );
    let text = stdout_of(&o);
    assert!(text.contains(&format!("note: reusing {tok_s}")), "{text}");
    assert!(text.contains("validation text"), "{text}");
    // Without --val there is no leak to warn about.
    let (_, o) = train_with("tok3", &["--epochs", "1", "--tokenizer", tok_s]);
    assert!(!stdout_of(&o).contains("note: reusing"));
}

#[test]
fn cli_generate_stream_refuses_seed_chars_outside_a_char_vocabulary() {
    let model = train("charlevel", &"the cat sat. ".repeat(40), "0", "1");
    let o = generate_on(&model, "XQZ", &["--max-tokens", "5", "--stream"]);
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("XQZ") || err.contains("vocab") || err.contains("char"),
        "{err}"
    );
}
