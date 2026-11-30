use super::*;

#[test]
fn a_token_file_holds_exactly_the_ids_training_would_see() {
    let d = Dir::new("same");
    let text = corpus(40);
    std::fs::write(d.s("c.txt"), &text).unwrap();
    let (tok, tok_bytes) = tokenizer(&d, &text);
    let (ok, out) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &d.s("tok.gguf"),
        "--out",
        &d.s("t.tok.gguf"),
    ]);
    assert!(ok, "{out}");
    assert!(
        out.contains("tokenized") && out.contains("40 documents"),
        "{out}"
    );
    let want = tok.encode_docs(&text);
    let (f, got) = all_ids(&d.s("t.tok.gguf"));
    assert_eq!(got, want);
    assert_eq!(
        (f.len(), f.documents(), f.vocab_size()),
        (want.len(), 40, tok.vocab_size())
    );
    assert_eq!(f.eos_id(), tok.eos_id().map(|e| e as u32));
    let sha: String = Sha256::digest(&tok_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(f.tokenizer_sha256(), sha);
}

#[test]
fn a_document_larger_than_the_read_chunk_still_matches() {
    let d = Dir::new("big");
    // About 1.3 MB in documents of ~20 KB each: separators fall on both sides of the 1 MiB chunk edge.
    let text = (0..64)
        .map(|i| corpus(900 + i))
        .collect::<Vec<_>>()
        .join(DOC_SEP);
    assert!(text.len() > (1 << 20) + 1000, "{}", text.len());
    std::fs::write(d.s("c.txt"), &text).unwrap();
    let (tok, _) = tokenizer(&d, &text[..200_000]);
    let (ok, out) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &d.s("tok.gguf"),
        "--out",
        &d.s("t.tok.gguf"),
    ]);
    assert!(ok, "{out}");
    assert_eq!(all_ids(&d.s("t.tok.gguf")).1, tok.encode_docs(&text));
}

#[test]
fn a_directory_is_its_files_in_order_joined_by_the_separator() {
    let d = Dir::new("dir");
    let (a, b) = (corpus(5), corpus(7));
    std::fs::create_dir_all(d.0.join("in/sub")).unwrap();
    std::fs::write(d.0.join("in/a.txt"), &a).unwrap();
    std::fs::write(d.0.join("in/sub/b.txt"), &b).unwrap();
    std::fs::write(d.0.join("in/.hidden"), "ignored").unwrap();
    let (tok, _) = tokenizer(&d, &format!("{a}{b}"));
    // The output sits inside the input directory: a second run must not read it back.
    let args = [
        "tokenize",
        &d.s("in"),
        "--tokenizer",
        &d.s("tok.gguf"),
        "--out",
        &d.s("in/out.tok.gguf"),
    ];
    for _ in 0..2 {
        let (ok, out) = tt(&args);
        assert!(ok, "{out}");
        assert_eq!(
            all_ids(&d.s("in/out.tok.gguf")).1,
            tok.encode_docs(&format!("{a}{DOC_SEP}{b}"))
        );
    }
}
