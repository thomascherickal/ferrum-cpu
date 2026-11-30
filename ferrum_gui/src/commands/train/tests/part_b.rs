use super::*;

#[test]
fn corpus_id_only_when_a_checkpoint_is_written() {
    let dir = tmp("train_corpus_id");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abc").unwrap();
    let c = corpus.to_string_lossy();
    assert_eq!(corpus_id(&params(json!({"corpusPath": c}))), Ok(None));
    let blank = params(json!({"corpusPath": c, "checkpointPath": "  "}));
    assert_eq!(corpus_id(&blank), Ok(None), "a blank path is no checkpoint");
    let with = params(json!({"corpusPath": c, "checkpointPath": "ck.fckp"}));
    let id = corpus_id(&with).unwrap().unwrap();
    assert_eq!(
        Some(id),
        slm_cli::hash::file_id(&c).ok(),
        "the CLI's identity"
    );
    let gone = params(json!({"corpusPath": dir.join("none.txt"), "checkpointPath": "ck"}));
    assert!(corpus_id(&gone)
        .unwrap_err()
        .starts_with("cannot read corpus "));
    let _ = std::fs::remove_dir_all(dir);
}

/// The CLI's token-file errors name its flags; the Train tab names its own fields instead.
#[test]
fn token_corpus_errors_speak_the_forms_language() {
    let dir = tmp("train_token_corpus");
    let text = "the small brown fox and the small cat ".repeat(4);
    let s = |n: &str| dir.join(n).to_string_lossy().into_owned();
    std::fs::write(s("c.txt"), &text).unwrap();
    let tok = ferrum_core::ByteBpeTokenizer::train(&text, 270).unwrap();
    let other = ferrum_core::ByteBpeTokenizer::train("other words entirely", 260).unwrap();
    std::fs::write(s("tok.gguf"), tok.to_gguf_bytes()).unwrap();
    std::fs::write(s("other.gguf"), other.to_gguf_bytes()).unwrap();
    slm_cli::tokenize::tokenize(
        &slm_cli::tokenize::TokenizeOptions {
            input: s("c.txt"),
            tokenizer: s("tok.gguf"),
            out: s("c.tok.gguf"),
            doc_sep: ferrum_core::DOC_SEP.into(),
            stop: ferrum_core::StopCondition::none(),
        },
        &mut |_| {},
    )
    .unwrap();
    let open = |extra: Value| {
        let mut e = json!({"corpusPath": s("c.tok.gguf"), "vocabSize": 270});
        for (k, v) in extra.as_object().unwrap() {
            e[k] = v.clone();
        }
        open_token_corpus(&params(e)).err()
    };
    let e = open(json!({"tokenizerPath": "  "})).unwrap();
    assert!(
        e.contains("the Tokenizer file field") && !e.contains("--tokenizer"),
        "{e}"
    );
    let e = open(json!({"tokenizerPath": s("tok.gguf"), "vocabSize": 0})).unwrap();
    assert!(
        e.contains("Vocab 0 (character-level)") && !e.contains("--vocab"),
        "{e}"
    );
    let e = open(json!({"tokenizerPath": s("other.gguf")})).unwrap();
    assert!(
        e.contains("run Tokenize corpus again") && !e.contains("`tokenize`"),
        "{e}"
    );
    assert_eq!(open(json!({"tokenizerPath": s("tok.gguf")})), None);
    let _ = std::fs::remove_dir_all(dir);
}
