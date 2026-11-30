use super::*;

#[test]
fn gguf_run_pipeline_end_to_end() {
    let bytes = synth_llama_with_tokenizer();
    let path = std::env::temp_dir().join(format!("ferrum_run_gguf_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();

    // 1. Streamed open (G-mmap).
    let g = Gguf::open(path.to_str().unwrap()).unwrap();
    assert_eq!(g.architecture(), Some("llama"));

    // 2. Import the model's own tokenizer (G-T).
    let tok = GgufTokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), 10);
    assert_eq!(tok.bos(), Some(0));
    assert_eq!(tok.eos(), Some(9));

    // 3. Load at int8 (and confirm f32 import works too — G-Q).
    let model = g.load_llama_prec(Some(QKind::Int8)).unwrap();
    assert_eq!(model.cfg.vocab_size, 10);
    assert_eq!(model.cfg.n_layers, 2);
    let f32_model = g.load_llama_prec(None).unwrap();
    assert_eq!(f32_model.cfg.vocab_size, 10);

    // 4. Encode a prompt with the imported tokenizer; ids must be in-vocab.
    let mut prompt = vec![tok.bos().unwrap()];
    prompt.extend(tok.encode("hi"));
    assert!(
        prompt.iter().all(|&t| t < model.cfg.vocab_size),
        "prompt {prompt:?} out of vocab"
    );
    assert_eq!(
        tok.decode(&tok.encode("hi")),
        "hi",
        "tokenizer must round-trip"
    );

    // 5. Generate (the CLI's exact call) and decode.
    let params = SamplingParams::with_temperature(0.8);
    let stops: Vec<usize> = tok.eos().into_iter().collect();
    let out = model
        .generate(&prompt, 8, &params, &stops, &mut Rng::new(7))
        .unwrap();
    assert!(out.iter().all(|&t| t < model.cfg.vocab_size));
    let _text = tok.decode(&out); // must not panic on any produced ids

    // Deterministic for a fixed seed.
    let again = model
        .generate(&prompt, 8, &params, &stops, &mut Rng::new(7))
        .unwrap();
    assert_eq!(out, again);

    let _ = std::fs::remove_file(&path);
}
