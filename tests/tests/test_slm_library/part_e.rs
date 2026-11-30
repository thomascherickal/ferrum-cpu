use super::*;

#[test]
fn test_threaded_training_reproducible_across_runs() {
    let corpus = "the quick brown fox jumps over the lazy dog near the calm river. ";
    let train = || {
        GenerativeSLM::train_transformer_threaded_with_callback(
            corpus,
            6,
            16,
            2,
            1,
            32,
            30,
            0.01,
            8,
            300,
            4,
            &mut Rng::new(7),
            |_, _| {},
        )
        .unwrap()
        .to_bytes()
        .unwrap()
    };
    assert_eq!(
        train(),
        train(),
        "threaded training is not reproducible run-to-run"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// evaluate: held-out cross-entropy / perplexity
// ─────────────────────────────────────────────────────────────────────────────
#[test]
fn test_evaluate_transformer_memorizes_training_corpus() {
    // A trivially periodic corpus is memorized, so perplexity on it approaches
    // the ideal 1.0 and cross-entropy approaches 0.
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer(corpus, 4, 16, 2, 1, 32, 40, 0.03, 8, 0, &mut rng)
        .unwrap();

    let eval = slm.evaluate(corpus).unwrap();
    assert_eq!(eval.num_predictions, corpus.chars().count());
    assert!(
        eval.perplexity >= 1.0,
        "perplexity cannot be below 1.0: {}",
        eval.perplexity
    );
    assert!(
        eval.perplexity < 1.5,
        "memorized perplexity too high: {}",
        eval.perplexity
    );
    assert!(
        eval.cross_entropy < 0.4,
        "memorized cross-entropy too high: {}",
        eval.cross_entropy
    );
    // bits/token is just cross_entropy re-expressed in base 2.
    assert!((eval.bits_per_token - eval.cross_entropy / std::f32::consts::LN_2).abs() < 1e-4);
}

#[test]
fn test_evaluate_perplexity_beats_uniform_baseline() {
    // After training, held-out perplexity must be well below the uniform-model
    // baseline (= vocabulary size), proving the model learned real structure.
    let corpus = "the calm river flows past green hills and quiet villages. \
        travelers walk along the winding road, telling stories of distant lands. \
        the old town wakes at dawn as merchants open their shops. ";
    let heldout = "the river flows past the green hills and the quiet town wakes at dawn. ";
    let mut rng = Rng::new(3);
    let slm = GenerativeSLM::train_transformer(corpus, 8, 16, 2, 1, 32, 25, 0.02, 16, 0, &mut rng)
        .unwrap();

    let eval = slm.evaluate(heldout).unwrap();
    let uniform = slm.meta.output_dim as f32; // perplexity of a uniform model
    assert!(eval.num_predictions > 0);
    assert!(
        eval.perplexity < uniform * 0.5,
        "held-out perplexity {} not below half the uniform baseline {}",
        eval.perplexity,
        uniform
    );
}
