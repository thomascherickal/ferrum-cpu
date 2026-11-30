use super::*;

#[test]
fn test_evaluate_works_for_char_and_bpe() {
    // evaluate() must dispatch correctly over char-level and BPE transformer
    // models — both return a finite, ≥1.0 perplexity.
    let corpus = "the quick brown fox jumps over the lazy dog. the calm river flows \
        past green hills and quiet villages near the winding road at dawn. ";

    let mut rng = Rng::new(13);
    let transformer =
        GenerativeSLM::train_transformer(corpus, 6, 8, 2, 1, 16, 6, 0.01, 16, 0, &mut rng).unwrap();
    let bpe = GenerativeSLM::train_transformer(corpus, 6, 8, 2, 1, 16, 6, 0.01, 16, 300, &mut rng)
        .unwrap();

    for (name, slm) in [("transformer", &transformer), ("bpe", &bpe)] {
        let eval = slm.evaluate(corpus).unwrap();
        assert!(eval.num_predictions > 0, "{name}: no predictions scored");
        assert!(eval.perplexity.is_finite(), "{name}: non-finite perplexity");
        assert!(
            eval.perplexity >= 1.0,
            "{name}: perplexity {} below 1.0",
            eval.perplexity
        );
        assert!(eval.cross_entropy >= 0.0, "{name}: negative cross-entropy");
    }
}

#[test]
fn test_evaluate_survives_gguf_roundtrip() {
    // A reloaded model must score identically to the in-memory one.
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(7);
    let slm =
        GenerativeSLM::train_transformer(corpus, 4, 16, 2, 1, 32, 2, 0.01, 8, 0, &mut rng).unwrap();

    let before = slm.evaluate(corpus).unwrap();
    let reloaded = GenerativeSLM::from_bytes(&slm.to_bytes_quantized().unwrap()).unwrap();
    let after = reloaded.evaluate(corpus).unwrap();
    assert_eq!(before.num_predictions, after.num_predictions);
    // QAT keeps int8 drift tiny, so perplexity is preserved to within a small
    // tolerance across the f32 → int8 serialization boundary.
    assert!(
        (before.perplexity - after.perplexity).abs() < 0.01,
        "evaluation drifted across save/load: {} → {}",
        before.perplexity,
        after.perplexity
    );
}

#[test]
fn test_evaluate_accepts_short_text_rejects_empty() {
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(7);
    let slm =
        GenerativeSLM::train_transformer(corpus, 8, 8, 2, 1, 16, 10, 0.01, 8, 0, &mut rng).unwrap();
    // Every token is scored (the first after BOS), so short text is fine...
    assert_eq!(slm.evaluate("abc").unwrap().num_predictions, 3);
    // ...but empty text has nothing to predict.
    assert!(slm.evaluate("").is_err());
}
