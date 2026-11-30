use super::*;

#[test]
fn bpe_generation_reprimes_once_per_half_window() {
    let slm = tiny_bpe_slm(); // context 8
    FEEDS.with(|f| f.set(0));
    let n = 400; // chars >> context
    let out = slm
        .generate_with(
            "the cat",
            n,
            &SamplingParams::with_temperature(0.8),
            &mut Rng::new(5),
        )
        .unwrap();
    assert!(out.chars().count() >= "the cat".len());
    // Each token costs one feed plus, every cap/2 tokens, a re-prime of cap/2
    // feeds: <= 2 feeds per token. The old path re-primed the whole window
    // for every token (about cap feeds per token).
    let tokens = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state)
        .unwrap()
        .encode(&out["the cat".len()..])
        .len();
    assert!(feeds() <= 2 * tokens + 16);
}

#[test]
fn seed_with_doc_separator_is_preserved() {
    let corpus = "the cat sat.<|endoftext|>the dog ran.<|endoftext|>".repeat(30);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 280,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(2), |_, _| {})
        .unwrap();
    let seed = "the cat sat.<|endoftext|>the";
    let out = slm.generate(seed, 20, 0.8, &mut Rng::new(1)).unwrap();
    assert!(out.starts_with(seed), "{out:?}");
    // The model may end the document early; it never exceeds the budget.
    assert!(out.chars().count() <= seed.chars().count() + 20);
}

#[test]
fn char_generation_reprimes_once_per_half_window() {
    let slm = tiny_char_slm(); // context 8
    FEEDS.with(|f| f.set(0));
    let n = 300;
    let out = slm.generate("abcabcab", n, 0.8, &mut Rng::new(1)).unwrap();
    assert_eq!(out.chars().count(), 8 + n);
    assert!(feeds() <= 2 * n + 16, "feeds={}", feeds());
}

#[test]
fn char_generation_reprimes_correctly_around_the_exact_window_size() {
    // A seed one short of, exactly at, and one past the context (8): the re-prime check is
    // `len > cap`, so the off-by-one edge is where a wrong comparison would show.
    let slm = tiny_char_slm();
    for seed in ["abcabca", "abcabcab", "abcabcabc"] {
        FEEDS.with(|f| f.set(0));
        let out = slm.generate(seed, 40, 0.8, &mut Rng::new(3)).unwrap();
        assert!(out.starts_with(seed), "{out:?}");
        assert_eq!(out.chars().count(), seed.len() + 40);
        // The initial prime (at most the window) plus <= 2 feeds per token.
        assert!(feeds() <= 8 + 2 * 40 + 16, "{seed:?}: feeds={}", feeds());
    }
}

#[test]
fn char_generation_survives_a_one_token_window() {
    // Window of 1: the half-window keeps at least one token.
    let corpus = "abab".repeat(30);
    let cfg = TransformerConfig {
        context_len: 1,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(1), |_, _| {})
        .unwrap();
    let out = slm.generate("a", 12, 0.8, &mut Rng::new(1)).unwrap();
    assert_eq!(out.chars().count(), 13);
}
