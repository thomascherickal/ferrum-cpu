use super::*;

#[test]
fn cached_log_probabilities_sum_to_the_librarys_rolling_score() {
    let (lib, bytes) = trained(true);
    let mut w = TokenModel::new(&bytes).unwrap();
    let text = "the cat sat";
    let mut ids = vec![lib.bos_id()];
    ids.extend(lib.encode_text(text).unwrap());
    assert!(ids.len() <= 16);
    let mut probs = w.prime(&ids_f32(&ids[..1])).unwrap();
    let mut logprob = 0.0f64;
    for &id in &ids[1..] {
        logprob += (probs[id] as f64).ln();
        probs = w.predict_next_cached(id).unwrap();
    }
    let want = lib.score_rolling(text).unwrap();
    assert_eq!(want.n_tokens, ids.len() - 1);
    assert!((logprob - want.logprob).abs() < 1e-3);
    // Greedy next token from the browser path equals the library's greedy continuation.
    let next = w.top_k_indices(&probs, 1)[0];
    let sampling = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    };
    let cont = lib
        .generate_tokens(text, 1, &[], &sampling, &mut Rng::new(0))
        .unwrap();
    let mut with_next = ids.clone();
    with_next.push(next);
    assert_eq!(
        lib.encode_text(&format!("{text}{}", cont.text)).unwrap(),
        with_next[1..].to_vec()
    );
}

#[test]
fn sample_from_probs_stable_at_low_temp_and_prime_rolls_back_on_error() {
    let (mut m, ctx, _) = setup();
    // Max prob 0.25 at temp 0.01 previously underflowed to 0/0 NaN and returned last index (3).
    assert_eq!(m.sample_from_probs(&[0.2, 0.25, 0.2, 0.1], 0.01, 0.5), 1);
    assert_eq!(m.sample_from_probs(&[-1.0, -2.0], 1.0, 0.5), 0);
    // +inf rejected and mid-context error resets cache_pos to 0.
    let mut bad = ctx[..4].to_vec();
    bad[2] = f32::INFINITY;
    assert!(m.prime(&bad).is_err());
    assert_eq!(m.cached_len(), 0);
}
