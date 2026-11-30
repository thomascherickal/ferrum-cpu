use super::*;

#[test]
fn generate_until_stops_at_boundary_bpe() {
    let corpus = "the quick brown fox jumps over the lazy dog. the quick brown fox \
        jumps over the lazy dog. the quick brown fox jumps over the lazy dog. ";
    let mut rng = Rng::new(11);
    let slm = GenerativeSLM::train_transformer(corpus, 8, 16, 2, 1, 32, 30, 0.01, 8, 300, &mut rng)
        .unwrap();
    let params = SamplingParams::with_temperature(0.5);
    let seed = "the quick";

    let out = slm
        .generate_until(seed, 40, " ", &params, &mut Rng::new(3))
        .unwrap();
    assert!(out.starts_with(seed));
    let n = out.chars().count();
    let stopped = slm
        .generate_until(seed, 40, "t", &params, &mut Rng::new(3))
        .unwrap();
    assert!(stopped.ends_with('t'));
    assert!(n == seed.chars().count() + 40 || out.ends_with(' '));
    // Deterministic.
    let a = slm
        .generate_until(seed, 40, " ", &params, &mut Rng::new(8))
        .unwrap();
    let b = slm
        .generate_until(seed, 40, " ", &params, &mut Rng::new(8))
        .unwrap();
    assert_eq!(a, b);
}

/// Regression (deferred minor): an unknown seed char in char-level
/// generation silently became token 0; it now errors naming the char.
#[test]
fn char_level_generate_rejects_an_unknown_seed_char() {
    let slm = tiny_char_slm();
    let p = greedy();
    for chars in [0usize, 5] {
        let err = slm
            .generate_with("abcXabc", chars, &p, &mut Rng::new(1))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("'X'") && err.contains("not in the model vocabulary"),
            "{err}"
        );
    }
    // A valid seed still generates; the error path leaves no state behind.
    let ok = slm
        .generate_with("abcabcab", 5, &p, &mut Rng::new(1))
        .unwrap();
    assert!(ok.starts_with("abcabcab"));
}

#[test]
fn generate_tokens_respects_budget_and_is_deterministic() {
    let slm = tiny_bpe_slm();
    let p = greedy();
    let a = slm
        .generate_tokens("the cat", 12, &[], &p, &mut Rng::new(1))
        .unwrap();
    let b = slm
        .generate_tokens("the cat", 12, &[], &p, &mut Rng::new(99))
        .unwrap();
    assert_eq!(a, b, "temperature 0 is argmax: the seed must not matter");
    assert_eq!(a.n_tokens, 12);
    assert_eq!(a.stop_reason, StopReason::MaxTokens);
    // Sampling at temperature 1 is deterministic for a fixed seed.
    let sp = SamplingParams::default();
    let s1 = slm
        .generate_tokens("the cat", 12, &[], &sp, &mut Rng::new(4))
        .unwrap();
    let s2 = slm
        .generate_tokens("the cat", 12, &[], &sp, &mut Rng::new(4))
        .unwrap();
    assert_eq!(s1, s2);
}

#[test]
fn held_back_is_the_longest_proper_stop_prefix_at_the_tail() {
    let st = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(held_back("abc", &[]), 0);
    assert_eq!(held_back("abc", &st(&["xyz", ""])), 0);
    assert_eq!(held_back("ab#", &st(&["##end"])), 1);
    assert_eq!(held_back("a##e", &st(&["##end"])), 3);
    assert_eq!(
        held_back("ab##end", &st(&["##end"])),
        0,
        "a full match is cut, not held"
    );
    assert_eq!(held_back("a\u{e9}", &st(&["\u{e9}\u{e9}", "\u{e9}x"])), 2);
    assert_eq!(held_back("ab", &st(&["b!", "ab!"])), 2, "longest wins");
}
