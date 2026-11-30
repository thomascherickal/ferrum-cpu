use super::*;

#[test]
fn eos_after_an_incomplete_character_flushes_a_replacement() {
    // Near-uniform sampling over bytes: sooner or later EOS follows a lone
    // UTF-8 lead byte, which is flushed lossily (never dropped silently).
    let slm = tiny_utf8_slm();
    let p = SamplingParams::with_temperature(50.0);
    let hit = (0..400u64).any(|seed| {
        let mut streamed = String::new();
        let out = slm
            .generate_stream_with("", 5000, &p, &mut Rng::new(seed), |f| streamed.push_str(f))
            .unwrap();
        assert_eq!(out, streamed, "fragments must add up to the output");
        out.chars().count() < 5000 && out.ends_with('\u{FFFD}')
    });
    assert!(hit, "no run ended with an incomplete character");
}

#[test]
fn char_level_models_without_blocks_use_the_full_forward_loop() {
    // bias_only_slm always predicts 'e' (the largest bias), so greedy
    // decoding is a closed form we can check, streamed and plain.
    let slm = bias_only_slm();
    let mut streamed = String::new();
    let out = slm
        .generate_stream_with("ab", 3, &greedy(), &mut Rng::new(1), |t| {
            streamed.push_str(t)
        })
        .unwrap();
    assert_eq!(out, "abeee");
    assert_eq!(streamed, "eee"); // the seed is never streamed

    // The seed is shorter than the window (left-padded) and longer than it.
    assert_eq!(
        slm.generate_with("a", 2, &greedy(), &mut Rng::new(1))
            .unwrap(),
        "aee"
    );
    assert_eq!(
        slm.generate_with("abcdabcd", 1, &greedy(), &mut Rng::new(1))
            .unwrap(),
        "abcdabcde"
    );

    // A stop string cuts the continuation as soon as it completes.
    let mut pieces = Vec::new();
    let cut = slm
        .generate_stream_until("ab", 10, "ee", &greedy(), &mut Rng::new(1), |t| {
            pieces.push(t.to_string())
        })
        .unwrap();
    assert_eq!(cut, "abee");
    assert_eq!(pieces, ["e", "e"]);

    // With temperature, every sampled char is still one of the vocabulary.
    let hot = SamplingParams::with_temperature(1.0);
    let out = slm.generate_with("ab", 30, &hot, &mut Rng::new(9)).unwrap();
    assert!(out.chars().all(|c| "abcde".contains(c)), "{out}");

    // An empty seed has nothing to condition on.
    assert_eq!(
        slm.generate_with("", 5, &greedy(), &mut Rng::new(1))
            .unwrap(),
        ""
    );
}
