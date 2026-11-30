use super::*;

#[test]
fn generation_with_params_is_deterministic_and_preserves_seed() {
    // End-to-end: the *_with API runs the cached transformer path with the
    // extra knobs and stays deterministic / seed-preserving.
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer(
        "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc",
        4,
        8,
        2,
        1,
        16,
        30,
        0.01,
        8,
        0,
        &mut rng,
    )
    .unwrap();
    let params = SamplingParams {
        temperature: 0.7,
        top_k: 3,
        top_p: 0.9,
        repetition_penalty: 1.2,
        ..SamplingParams::default()
    };
    let a = slm
        .generate_with("abca", 10, &params, &mut Rng::new(99))
        .unwrap();
    let b = slm
        .generate_with("abca", 10, &params, &mut Rng::new(99))
        .unwrap();
    assert_eq!(a, b, "generation must be deterministic for a fixed RNG");
    assert!(a.starts_with("abca"));
    assert_eq!(a.chars().count(), 4 + 10);
}

#[test]
fn generate_until_stops_at_boundary_char_level() {
    let corpus: String = "abc".repeat(40);
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer(&corpus, 4, 8, 2, 1, 16, 40, 0.01, 8, 0, &mut rng)
        .unwrap();
    let params = SamplingParams::with_temperature(0.1); // near-greedy

    let out = slm
        .generate_until("abca", 30, "c", &params, &mut Rng::new(2))
        .unwrap();
    assert!(out.starts_with("abca"));
    assert!(out.ends_with('c'), "should stop right after a 'c': {out:?}");
    assert!(out.chars().count() < 4 + 30, "did not stop early: {out:?}");

    // Deterministic for a fixed RNG.
    let a = slm
        .generate_until("abca", 30, "c", &params, &mut Rng::new(5))
        .unwrap();
    let b = slm
        .generate_until("abca", 30, "c", &params, &mut Rng::new(5))
        .unwrap();
    assert_eq!(a, b);

    // Empty stop disables early stopping → exactly the full budget.
    let full = slm
        .generate_until("abca", 12, "", &params, &mut Rng::new(5))
        .unwrap();
    assert_eq!(full.chars().count(), 4 + 12);
}

#[test]
fn generate_stream_until_fragments_match_continuation() {
    let corpus: String = "abc".repeat(40);
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer(&corpus, 4, 8, 2, 1, 16, 40, 0.01, 8, 0, &mut rng)
        .unwrap();
    let params = SamplingParams::with_temperature(0.1);

    let mut streamed = String::new();
    let full = slm
        .generate_stream_until("abca", 30, "c", &params, &mut Rng::new(9), |f| {
            streamed.push_str(f)
        })
        .unwrap();
    let cont: String = full.chars().skip("abca".chars().count()).collect();
    assert_eq!(
        streamed, cont,
        "streamed fragments must equal the stopped continuation"
    );
    assert!(full.ends_with('c'));
}
