use super::*;

#[test]
fn errors_name_the_problem_and_a_stop_writes_nothing() {
    dummy_progress(TokenizeProgress {
        file: 0,
        files: 0,
        path: String::new(),
        bytes_done: 0,
        bytes_total: 0,
        tokens: 0,
    });
    let d = tmp("errors");
    let docs = docs(4);
    let text = d.join("c.txt");
    std::fs::write(&text, docs.join(DOC_SEP)).unwrap();
    let (tokp, _) = tokenizer(&d, &docs.join(DOC_SEP));
    let o = options(&d, &text);

    let mut missing = options(&d, &text);
    missing.tokenizer = d.join("nope.gguf").to_string_lossy().into();
    assert!(tokenize(&missing, &mut dummy_progress)
        .unwrap_err()
        .starts_with("cannot read tokenizer "));
    let mut same = options(&d, &text);
    same.out = same.input.clone();
    assert!(tokenize(&same, &mut dummy_progress)
        .unwrap_err()
        .contains("are the same file"));
    let empty = d.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(tokenize(&options(&d, &empty), &mut dummy_progress)
        .unwrap_err()
        .starts_with("no files found under"));
    let mut unwrite = options(&d, &text);
    unwrite.out = text.join("out.tokens").to_string_lossy().into();
    assert!(tokenize(&unwrite, &mut dummy_progress).is_err());

    // Invalid UTF-8: the file and the byte.
    let bad = d.join("bad.txt");
    std::fs::write(&bad, b"fine text\xff").unwrap();
    let e = tokenize(&options(&d, &bad), &mut dummy_progress).unwrap_err();
    assert!(
        e.contains("bad.txt") && e.contains("invalid UTF-8 at byte 9"),
        "{e}"
    );
    assert!(!Path::new(&o.out).exists(), "a failed run writes nothing");

    let empty = d.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let e = tokenize(&options(&d, &empty), &mut dummy_progress).unwrap_err();
    assert!(e.contains("corpus is empty"), "{e}");

    // A stop requested at the first document.
    o.stop
        .cancel_flag()
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(tokenize(&o, &mut dummy_progress).unwrap_err(), CANCELLED);
    assert!(!Path::new(&o.out).exists() && tokp.exists());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn a_tokenizer_without_eos_an_unreadable_tokenizer_and_a_missing_input_are_refused() {
    let d = tmp("noeos");
    let text = d.join("c.txt");
    std::fs::write(&text, "some text").unwrap();
    // A byte-level tokenizer has no <|endoftext|> id.
    std::fs::write(
        d.join("tok.gguf"),
        ByteBpeTokenizer::byte_level().to_gguf_bytes(),
    )
    .unwrap();
    let e = tokenize(&options(&d, &text), &mut dummy_progress).unwrap_err();
    assert!(e.contains("no <|endoftext|> id"), "{e}");
    // A file that is not a tokenizer.
    std::fs::write(d.join("tok.gguf"), b"not a gguf at all").unwrap();
    assert!(tokenize(&options(&d, &text), &mut dummy_progress).is_err());
    // A tokenizer that is fine, with an input that does not exist.
    tokenizer(&d, "some text to learn from");
    let e = tokenize(&options(&d, &d.join("missing.txt")), &mut dummy_progress).unwrap_err();
    assert!(e.contains("missing.txt"), "{e}");
    let _ = std::fs::remove_dir_all(d);
}
