use super::*;

#[test]
fn test_hex_conversion_roundtrip() {
    let test_chars = vec!['a', 'z', ' ', '\n', '🌸', '1', '$'];
    for ch in test_chars {
        let hex = char_to_hex(ch);
        let decoded = hex_to_char(&hex);
        assert_eq!(ch, decoded, "Hex roundtrip failed for '{}' ({})", ch, hex);
    }
}

#[test]
fn test_hex_conversion_invalid_fallback() {
    // Should fallback gracefully to a space or a standard character
    let ch = hex_to_char("invalid_hex_string_123");
    assert_eq!(ch, ' ');
}

#[test]
fn test_trained_slm_covers_full_vocab_in_sorted_order() {
    // Characters that never appear as a target (here: nothing after the last
    // 'g'... vocab includes ' ' and '\n' which never appear at all) must still
    // be registered classes, in sorted order — the guarantee the padding rows
    // used to provide.
    let corpus = "abcdefg";
    let mut rng = Rng::new(5);
    let slm =
        GenerativeSLM::train_transformer(corpus, 3, 8, 2, 1, 16, 5, 0.01, 4, 0, &mut rng).unwrap();
    let expected: Vec<String> = corpus_vocab(corpus)
        .iter()
        .map(|&c| char_to_hex(c))
        .collect();
    assert_eq!(slm.meta.class_names, expected);
    assert_eq!(slm.meta.output_dim, expected.len());
}

#[test]
fn test_transformer_slm_training_and_generation_roundtrip() {
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let context_len = 4;
    let mut rng = Rng::new(7);

    // Train a real causal transformer end-to-end with Adam.
    let mut losses: Vec<f32> = Vec::new();
    let slm = GenerativeSLM::train_transformer_with_callback(
        corpus,
        context_len,
        8,    // embed_dim
        2,    // num_heads
        1,    // num_blocks
        16,   // hidden_dim
        15,   // epochs
        0.03, // lr (Adam)
        8,    // batch_size
        0,    // vocab_size (0 = character-level)
        &mut rng,
        |_, loss| losses.push(loss),
    )
    .unwrap();

    // Loss must drop substantially on this trivially periodic corpus.
    assert!(
        losses.last().unwrap() < &(losses[0] * 0.5),
        "loss did not halve: {} → {}",
        losses[0],
        losses.last().unwrap()
    );

    // Metadata reflects the token-ID input contract.
    assert_eq!(slm.meta.task, TaskType::TransformerSLM);
    assert_eq!(slm.meta.input_dim, context_len);
    assert_eq!(slm.meta.output_dim, slm.meta.class_names.len());

    // Greedy-ish generation continues the abc pattern.
    let generated = slm.generate("abca", 12, 0.1, &mut rng).unwrap();
    assert!(generated.starts_with("abca"));
    assert!(generated.chars().count() == 4 + 12);
    // The trained model should keep cycling a→b→c.
    assert!(
        generated.contains("bcabc"),
        "unexpected generation: {generated:?}"
    );

    // Serialization roundtrip preserves behaviour.
    let bytes = slm.to_bytes().unwrap();
    let reloaded = GenerativeSLM::from_bytes(&bytes).unwrap();
    assert_eq!(reloaded.meta.task, TaskType::TransformerSLM);
    let mut rng2 = Rng::new(123);
    let mut rng3 = Rng::new(123);
    let a = slm.generate("abca", 8, 0.1, &mut rng2).unwrap();
    let b = reloaded.generate("abca", 8, 0.1, &mut rng3).unwrap();
    assert_eq!(a, b, "reloaded model generates differently");
}
