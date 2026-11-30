use super::*;

#[test]
fn sampling_ignores_out_of_vocabulary_recent_tokens() {
    let logits = [0.5f32, -1.2, 2.3];
    let params = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 1.5,
        ..SamplingParams::default()
    };
    let a = sample_with_params(&logits, &params, &[99], &mut Rng::new(1));
    assert_eq!(
        a,
        sample_with_params(&logits, &params, &[], &mut Rng::new(1))
    );
}

#[test]
fn equality_ignores_the_cancel_flag_and_clones_share_it() {
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let p = SamplingParams {
        cancel: Some(flag.clone()),
        ..SamplingParams::default()
    };
    assert_eq!(p, SamplingParams::default());
    assert_ne!(p, SamplingParams::with_temperature(0.5));
    let q = p.clone();
    assert!(!q.is_cancelled() && !SamplingParams::default().is_cancelled());
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(q.is_cancelled(), "a clone sees a flag set later");
}

#[test]
fn sampling_top_p_one_equals_disabled() {
    let logits = [0.5f32, -1.2, 2.3, 0.0, 1.1];
    let off = SamplingParams::default();
    let one = SamplingParams {
        top_p: 1.0,
        ..SamplingParams::default()
    };
    let (mut a, mut b) = (Rng::new(5), Rng::new(5));
    for _ in 0..100 {
        assert_eq!(
            sample_with_params(&logits, &off, &[], &mut a),
            sample_with_params(&logits, &one, &[], &mut b)
        );
    }
}

#[test]
fn temperature_only_params_match_legacy_sampler() {
    // The pre-I2 sampler: temperature softmax + one next_f32 draw. The new
    // sampler with temperature-only params must reproduce it bit-for-bit.
    let logits = [0.5f32, -1.2, 2.3, 0.0, 1.1, -0.4];
    let temp = 0.8f32;
    let legacy = |logits: &[f32], rng: &mut Rng| -> usize {
        let t = temp.max(0.01);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = logits.iter().map(|&l| ((l - max) / t).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        let r = rng.next_f32();
        let mut c = 0.0;
        p.iter()
            .position(|&pi| {
                c += pi;
                r <= c
            })
            .unwrap_or(p.len() - 1)
    };
    let params = SamplingParams::with_temperature(temp);
    let mut r1 = Rng::new(42);
    let mut r2 = Rng::new(42);
    for _ in 0..200 {
        assert_eq!(
            legacy(&logits, &mut r1),
            sample_with_params(&logits, &params, &[], &mut r2)
        );
    }
}
