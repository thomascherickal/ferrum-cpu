use super::*;

#[test]
fn finetune_gguf_cli_rejects_bad_input() {
    let d = tmp("errors");
    let tokenless = d.join("n.gguf");
    std::fs::write(&tokenless, tiny_llama_gguf_with_tokens(&[])).unwrap();
    let model = d.join("m.gguf");
    std::fs::write(&model, tiny_llama_gguf_with_tokens(&letter_vocab())).unwrap();
    let corpus = d.join("c.txt");
    std::fs::write(&corpus, "abc").unwrap();
    let (n, m, c) = (
        tokenless.to_str().unwrap(),
        model.to_str().unwrap(),
        corpus.to_str().unwrap(),
    );
    let o = d.join("o.flck");
    let o = o.to_str().unwrap();

    let usage = tt(&["finetune-gguf", m]);
    assert!(
        !usage.status.success() && text(&usage).contains("usage:"),
        "{}",
        text(&usage)
    );
    let missing = tt(&["finetune-gguf", "/no/such.gguf", c, o]);
    assert!(
        text(&missing).contains("cannot open GGUF"),
        "{}",
        text(&missing)
    );
    let no_tok = tt(&["finetune-gguf", n, c, o]);
    assert!(!no_tok.status.success(), "{}", text(&no_tok));
    let no_corpus = tt(&["finetune-gguf", m, "/no/such.txt", o]);
    assert!(
        text(&no_corpus).contains("cannot read corpus"),
        "{}",
        text(&no_corpus)
    );
    let short = tt(&["finetune-gguf", m, c, o, "--seq", "9"]);
    assert!(
        text(&short).contains("supply more text"),
        "{}",
        text(&short)
    );
    let lr = tt(&["finetune-gguf", m, c, o, "--lr", "-1"]);
    assert!(!lr.status.success(), "{}", text(&lr));
    let res = tt(&[
        "finetune-gguf",
        m,
        c,
        o,
        "--seq",
        "2",
        "--resume",
        "/no/such.flck",
    ]);
    assert!(
        text(&res).contains("checkpoint /no/such.flck does not exist"),
        "{}",
        text(&res)
    );
    assert!(!std::path::Path::new(o).exists());
}
