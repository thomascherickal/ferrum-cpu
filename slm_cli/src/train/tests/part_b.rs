use super::*;

#[test]
fn trains_from_a_token_file_with_its_tokenizer() {
    let t = Tmp::new("train_tokens");
    let text = "the small brown fox and the small cat ".repeat(6);
    let corpus = t.write("c.txt", &text);
    let tok = t.write(
        "tok.gguf",
        ByteBpeTokenizer::train(&text, 280).unwrap().to_gguf_bytes(),
    );
    let file = t.path("c.tok.gguf");
    slm_cli::tokenize::tokenize(
        &slm_cli::tokenize::TokenizeOptions {
            input: corpus,
            tokenizer: tok.clone(),
            out: file.clone(),
            doc_sep: ferrum_core::DOC_SEP.into(),
            stop: ferrum_core::StopCondition::none(),
        },
        &mut |_| {},
    )
    .unwrap();
    let model = t.path("m.gguf");
    let micro: Vec<&str> = MICRO
        .iter()
        .copied()
        .filter(|f| *f != "--vocab" && *f != "0")
        .collect();
    let mut raw = vec![file.as_str(), model.as_str()];
    raw.extend_from_slice(&micro);
    assert!(err(train(&raw)).contains("needs --tokenizer"));
    raw.extend_from_slice(&["--tokenizer", &tok, "--sample"]);
    train(&raw).unwrap();
    let slm = GenerativeSLM::load(&model).unwrap();
    let vocab = ByteBpeTokenizer::from_gguf_bytes(&std::fs::read(&tok).unwrap())
        .unwrap()
        .vocab_size();
    assert_eq!(slm.meta.output_dim, vocab, "the token file's vocabulary");
}
