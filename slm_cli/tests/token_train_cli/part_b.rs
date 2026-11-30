use super::*;

#[test]
fn info_describes_a_token_file() {
    let e = Env::new("info");
    let (ok, out) = tt(&["info", &e.s("c.tok.gguf")]);
    assert!(ok, "{out}");
    for want in [
        "(ferrum-tokens)",
        "pre-tokenized corpus",
        "Tokens    : ",
        "Documents : 60",
        "Vocab     : 300",
        "EOS id    : ",
        "sha256 ",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

#[test]
fn validation_from_a_token_file_trains_and_reports_perplexity() {
    let e = Env::new("val");
    let (ok, out) = e.train(
        "c.tok.gguf",
        "v.gguf",
        &["--epochs", "3", "--val", "0.2", "--threads", "1"],
    );
    assert!(ok, "{out}");
    assert!(out.contains("val ppl"), "{out}");
    assert!(Path::new(&e.s("v.gguf")).exists());
}

#[test]
fn existing_models_sampling_and_misuse_are_handled() {
    let e = Env::new("misuse");
    let (ok, out) = e.train("c.tok.gguf", "m.gguf", &["--epochs", "1", "--sample"]);
    assert!(ok && out.contains("── sample ──"), "{out}");
    let (ok, out) = e.train("c.tok.gguf", "m.gguf", &["--epochs", "1"]);
    assert!(ok && out.contains("already exists"), "{out}");

    let (i, m) = (e.s("c.tok.gguf"), e.s("n.gguf"));
    // The tokenizer is mandatory, and must be the one the tokens were made with.
    let (ok, out) = tt(&["train", &i, &m]);
    assert!(!ok && out.contains("needs --tokenizer"), "{out}");
    std::fs::write(
        e.s("other.txt"),
        "completely different text for another tokenizer. ".repeat(40),
    )
    .unwrap();
    let (ok, out) = tt(&[
        "train",
        &e.s("other.txt"),
        &e.s("o.gguf"),
        "--vocab",
        "280",
        "--epochs",
        "1",
        "--tokenizer",
        &e.s("other.gguf"),
    ]);
    assert!(ok, "{out}");
    let (ok, out) = tt(&["train", &i, &m, "--tokenizer", &e.s("other.gguf")]);
    assert!(
        !ok && out.contains("is not the tokenizer") && out.contains("re-run `tokenize`"),
        "{out}"
    );
    let (ok, out) = tt(&[
        "train",
        &i,
        &m,
        "--tokenizer",
        &e.s("tok.gguf"),
        "--vocab",
        "0",
    ]);
    assert!(!ok && out.contains("--vocab 0"), "{out}");
    // A model file is a GGUF but not a token file.
    let (ok, out) = tt(&["train", &e.s("m.gguf"), &m, "--tokenizer", &e.s("tok.gguf")]);
    assert!(!ok && out.contains("not a ferrum-tokens file"), "{out}");
    // A truncated token file is reported, not trained on.
    let bytes = std::fs::read(&i).unwrap();
    std::fs::write(e.s("cut.tok.gguf"), &bytes[..bytes.len() - 40]).unwrap();
    let (ok, out) = tt(&[
        "train",
        &e.s("cut.tok.gguf"),
        &m,
        "--tokenizer",
        &e.s("tok.gguf"),
    ]);
    assert!(!ok && out.contains("past"), "{out}");
    assert!(!Path::new(&m).exists());
    // `run` needs text.
    let (ok, out) = tt(&["run", &i, &m, "hello", "--tokenizer", &e.s("tok.gguf")]);
    assert!(!ok && out.contains("token file"), "{out}");
}
