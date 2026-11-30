use super::*;

#[test]
fn top_k_restricts_support_to_k_tokens() {
    // One clearly-dominant pair; top_k=2 must never sample outside them.
    let logits = [5.0f32, 4.0, -2.0, -3.0, -5.0];
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    };
    let mut rng = Rng::new(7);
    for _ in 0..500 {
        let idx = sample_with_params(&logits, &params, &[], &mut rng);
        assert!(
            idx == 0 || idx == 1,
            "top_k=2 sampled out-of-support idx {idx}"
        );
    }
}

#[test]
fn top_p_nucleus_keeps_minimal_high_prob_set() {
    // Token 0 alone exceeds p=0.5, so nucleus sampling must always pick it.
    let logits = [10.0f32, 1.0, 0.5, 0.0];
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.5,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    };
    let mut rng = Rng::new(3);
    for _ in 0..500 {
        assert_eq!(sample_with_params(&logits, &params, &[], &mut rng), 0);
    }
}

#[test]
fn repetition_penalty_suppresses_recent_tokens() {
    // Token 0 dominates; penalising it (present in `recent`) shifts mass to 1.
    let logits = [4.0f32, 3.0, -2.0];
    let recent = [0usize];
    let penalised = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 100.0,
        ..SamplingParams::default()
    };
    let mut rng = Rng::new(11);
    let mut ones = 0;
    for _ in 0..1000 {
        if sample_with_params(&logits, &penalised, &recent, &mut rng) == 1 {
            ones += 1;
        }
    }
    // Without the penalty token 0 wins ~73% of the time; with a heavy penalty
    // token 1 should dominate.
    assert!(
        ones > 800,
        "repetition penalty did not redirect mass: {ones}/1000 → token 1"
    );
}

#[test]
fn zero_temperature_is_argmax() {
    let logits = [0.1f32, 2.0, 1.9, -1.0];
    for t in [0.0, -1.0] {
        let p = SamplingParams {
            temperature: t,
            ..SamplingParams::default()
        };
        for s in 0..20 {
            assert_eq!(sample_with_params(&logits, &p, &[], &mut Rng::new(s)), 1);
        }
    }
    // Greedy still honours the repetition penalty (applied to raw logits).
    let p = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 2.0,
        ..SamplingParams::default()
    };
    assert_eq!(sample_with_params(&logits, &p, &[1], &mut Rng::new(0)), 2);
    // Greedy draws nothing from the RNG.
    let mut r = Rng::new(3);
    let before = r.next_u64();
    let mut r2 = Rng::new(3);
    sample_with_params(&logits, &greedy(), &[], &mut r2);
    assert_eq!(r2.next_u64(), before);
}
