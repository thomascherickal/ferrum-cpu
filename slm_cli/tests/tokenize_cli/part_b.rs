use super::*;

#[test]
fn a_custom_separator_splits_documents_and_inserts_eos() {
    let d = Dir::new("sep");
    let text = "one two\n====\nthree four\n====\nfive";
    std::fs::write(d.s("c.txt"), text).unwrap();
    let (tok, _) = tokenizer(&d, text);
    let (ok, out) = tt(&[
        "tokenize",
        &d.s("c.txt"),
        "--tokenizer",
        &d.s("tok.gguf"),
        "--out",
        &d.s("t.tok.gguf"),
        "--doc-sep",
        "\n====\n",
    ]);
    assert!(ok, "{out}");
    let (f, got) = all_ids(&d.s("t.tok.gguf"));
    let want = tok.encode_docs(&text.replace("\n====\n", DOC_SEP));
    assert_eq!(got, want);
    assert_eq!(f.documents(), 3);
}
