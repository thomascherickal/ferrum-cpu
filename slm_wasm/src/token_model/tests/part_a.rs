use super::*;

#[test]
fn predict_next_matches_library_forward() {
    let (m, ctx, want) = setup();
    assert_eq!(m.predict_next(&ctx).unwrap(), want);
    assert_eq!(want.len(), m.vocab_size());
}

#[test]
fn prime_then_cached_equals_full_forward() {
    let (mut m, ctx, want) = setup();
    m.prime(&ctx[..8]).unwrap();
    let mut got = Vec::new();
    for &id in &ctx[8..] {
        got = m.predict_next_cached(id as usize).unwrap();
    }
    assert_eq!(m.cached_len(), 16);
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
    // Priming again restarts from position 0.
    assert_eq!(m.prime(&ctx).unwrap(), got);
    assert_eq!(m.cached_len(), 16);
}

#[test]
fn predict_next_rejects_out_of_vocab_id() {
    let (mut m, mut ctx, _) = setup();
    ctx[3] = m.vocab_size() as f32;
    assert!(m.predict_next(&ctx).is_err());
    assert!(m.prime(&ctx).is_err());
    let (_, ctx, _) = setup();
    m.prime(&ctx[..4]).unwrap();
    assert!(m.predict_next_cached(m.vocab_size()).is_err());
}

/// Regression (audit 2026-11-05, A1): a negative or NaN id from JS saturated to token 0.
#[test]
fn predict_next_and_prime_reject_negative_and_nan_ids() {
    let (mut m, ctx, _) = setup();
    for bad in [-1.0, f32::NAN] {
        let mut c = ctx.clone();
        c[3] = bad;
        assert!(m.predict_next(&c).is_err(), "predict_next took {bad}");
        assert!(m.prime(&c).is_err(), "prime took {bad}");
    }
}

#[test]
fn predict_next_rejects_empty_context() {
    let (mut m, ctx, _) = setup();
    let e = m.predict_next(&[]).unwrap_err();
    assert_eq!(e, "Context must have exactly 16 elements, got 0");
    assert_eq!(
        m.prime(&[]).unwrap_err(),
        "Context must have 1..=16 tokens, got 0"
    );
    let long = [ctx.clone(), vec![0.0]].concat();
    assert_eq!(
        m.prime(&long).unwrap_err(),
        "Context must have 1..=16 tokens, got 17"
    );
    assert_eq!(
        m.predict_next_cached(0).unwrap_err(),
        "Call prime(context) before predict_next_cached"
    );
}

#[test]
fn sample_from_probs_temperature_zero_is_argmax() {
    let (m, _, _) = setup();
    let probs = [0.1, 0.2, 0.6, 0.1];
    for r in [0.0, 0.3, 0.99, 1.0] {
        assert_eq!(m.sample_from_probs(&probs, 0.0, r), 2, "r={r}");
    }
}

#[test]
fn sample_from_probs_bad_input_never_panics() {
    let (m, _, _) = setup();
    assert_eq!(m.sample_from_probs(&[], 1.0, 0.5), 0);
    assert!(m.sample_from_probs(&[f32::NAN, f32::NAN], 1.0, 0.5) < 2);
    assert!(m.sample_from_probs(&[0.0, 0.0, 0.0], 1.0, 0.5) < 3);
    assert!(m.sample_from_probs(&[0.5, 0.5], f32::NAN, f32::NAN) < 2);
    // A draw past the end of the cumulative sum lands on the last index.
    assert_eq!(m.sample_from_probs(&[0.25, 0.25], 1.0, 1.0), 1);
}

#[test]
fn top_k_indices_k_larger_than_vocab() {
    let (m, _, _) = setup();
    assert_eq!(m.top_k_indices(&[0.1, 0.7, 0.2], 10), vec![1, 2, 0]);
    assert_eq!(m.top_k_indices(&[0.1, 0.7, 0.2], 0), Vec::<usize>::new());
    assert!(m.top_k_indices(&[], 3).is_empty());
}
