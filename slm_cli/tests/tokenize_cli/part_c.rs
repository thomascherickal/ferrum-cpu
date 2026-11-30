use super::*;

#[test]
fn bad_input_is_reported_and_leaves_no_output() {
    let d = Dir::new("err");
    let text = corpus(5);
    std::fs::write(d.s("c.txt"), &text).unwrap();
    let out_path = d.s("t.tok.gguf");
    let tok_path = d.s("tok.gguf");
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &tok_path,
        "--out",
        &out_path,
    ]);
    assert!(
        !ok && m.contains("cannot read tokenizer") && m.contains("--tokenizer"),
        "{m}"
    );
    tokenizer(&d, &text);
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &d.s("c.txt"),
        "--out",
        &out_path,
    ]);
    assert!(!ok && m.contains("same file"), "{m}");
    std::fs::write(d.s("junk.gguf"), b"not gguf").unwrap();
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &d.s("junk.gguf"),
        "--out",
        &out_path,
    ]);
    assert!(!ok && m.starts_with("error:"), "{m}");
    std::fs::write(d.s("bad.txt"), [b'a', 0xFF, b'b']).unwrap();
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("bad.txt"),
        "--tokenizer",
        &tok_path,
        "--out",
        &out_path,
    ]);
    assert!(!ok && m.contains("invalid UTF-8 at byte 1"), "{m}");
    std::fs::write(d.s("empty.txt"), "").unwrap();
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("empty.txt"),
        "--tokenizer",
        &tok_path,
        "--out",
        &out_path,
    ]);
    assert!(!ok && m.contains("empty"), "{m}");
    let (ok, m) = tt(&[
        "tokenize",
        &d.s("nope.txt"),
        "--tokenizer",
        &tok_path,
        "--out",
        &out_path,
    ]);
    assert!(!ok && m.contains("does not exist"), "{m}");
    assert!(!std::path::Path::new(&out_path).exists());
    assert!(!std::path::Path::new(&format!("{out_path}.tmp")).exists());
    // Missing flags and unknown flags.
    let (ok, m) = tt(&["tokenize", &d.s("c.txt")]);
    assert!(
        !ok && m.contains("usage: train_transformer tokenize"),
        "{m}"
    );
    let (ok, m) = tt(&["tokenize", &d.s("c.txt"), "--bogus", "1"]);
    assert!(
        !ok && m.contains("unknown flag --bogus for 'tokenize'"),
        "{m}"
    );
    let (ok, m) = tt(&["tokenize", "--help"]);
    assert!(
        ok && m.contains("--tokenizer <S>")
            && m.contains("--doc-sep <S>")
            && m.contains("--out <S>"),
        "{m}"
    );
}
