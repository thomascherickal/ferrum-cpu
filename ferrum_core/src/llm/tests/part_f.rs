use super::*;

#[test]
fn generate_is_deterministic_and_respects_eos() {
    let model = tiny_model();
    let params = SamplingParams::with_temperature(0.8);
    let a = model
        .generate(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7))
        .unwrap();
    let b = model
        .generate(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7))
        .unwrap();
    assert_eq!(a, b, "generation must be deterministic for a fixed seed");
    assert_eq!(a.len(), 10);
    assert!(a.iter().all(|&t| t < model.cfg.vocab_size));

    // Greedy with an eos that will be hit stops early (temperature→0 ≈ argmax).
    let greedy = SamplingParams::with_temperature(0.01);
    let first = model
        .generate(&[1, 2, 3], 1, &greedy, &[], &mut Rng::new(1))
        .unwrap()[0];
    let stopped = model
        .generate(&[1, 2, 3], 10, &greedy, &[first], &mut Rng::new(1))
        .unwrap();
    assert_eq!(
        stopped,
        vec![first],
        "should stop at eos on the first token"
    );
}

#[test]
fn generate_topk1_is_greedy_regardless_of_seed() {
    // top_k = 1 collapses sampling to argmax, so two different seeds must
    // produce identical output — proof the knob reaches the sampler.
    let m = tiny_model();
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    };
    let a = m
        .generate(&[1, 2], 8, &params, &[], &mut Rng::new(7))
        .unwrap();
    let b = m
        .generate(&[1, 2], 8, &params, &[], &mut Rng::new(999))
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn embed_rejects_out_of_range_token() {
    let model = tiny_model();
    assert!(model.embed(999).is_err());
}

#[test]
fn rmsnorm_forward_multirow_and_width_check() {
    let rn = RmsNorm::new(vec![1.0; 4], 1e-6);
    let x = Tensor::matrix(2, 4, det(8, 1)).unwrap();
    let y = rn.forward(&x).unwrap();
    assert_eq!(y.shape, vec![2, 4]);
    // Wrong width is rejected.
    let bad = Tensor::matrix(1, 3, vec![0.0; 3]).unwrap();
    assert!(rn.forward(&bad).is_err());
}

#[test]
fn attention_rejects_odd_or_oversized_rope_dim() {
    // rope_dim must be even and ≤ head_dim.
    assert!(Attention::new(
        lin(8, 8, 1),
        lin(8, 8, 2),
        lin(8, 8, 3),
        lin(8, 8, 4),
        2,
        2,
        4,
        5,
        10000.0,
        RopeType::Norm,
    )
    .is_err());
    assert!(Attention::new(
        lin(8, 8, 1),
        lin(8, 8, 2),
        lin(8, 8, 3),
        lin(8, 8, 4),
        2,
        2,
        4,
        6,
        10000.0,
        RopeType::Norm,
    )
    .is_err());
}
