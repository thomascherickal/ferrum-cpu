use super::*;

#[test]
fn generate_rejects_empty_prompt() {
    let model = tiny_model();
    let p = SamplingParams::with_temperature(1.0);
    assert!(model.generate(&[], 4, &p, &[], &mut Rng::new(1)).is_err());
}

#[test]
fn generation_stops_at_the_context_window_and_rejects_a_prompt_that_fills_it() {
    let model = tiny_model(); // context_len 32
    let p = SamplingParams::with_temperature(0.0);
    let ctx = model.cfg.context_len;
    // An absurd budget is clamped to the room left: ctx - prompt tokens.
    let out = model
        .generate(&[1, 2, 3], usize::MAX, &p, &[], &mut Rng::new(1))
        .unwrap();
    assert_eq!(out.len(), ctx - 3);
    // The last free slot is usable; one more prompt token leaves none.
    let prompt: Vec<usize> = (0..ctx - 1).map(|i| i % 5).collect();
    assert_eq!(
        model
            .generate(&prompt, 10, &p, &[], &mut Rng::new(1))
            .unwrap()
            .len(),
        1
    );
    let full: Vec<usize> = (0..ctx).map(|i| i % 5).collect();
    let e = model
        .generate(&full, 1, &p, &[], &mut Rng::new(1))
        .unwrap_err();
    assert!(e.to_string().contains("does not fit"), "{e}");
    // A zero budget still returns nothing, without error.
    assert!(model
        .generate(&[1], 0, &p, &[], &mut Rng::new(1))
        .unwrap()
        .is_empty());
}

#[test]
fn cache_clear_resets_state() {
    let model = tiny_model();
    let mut cache = LlamaCache::new(model.blocks.len());
    model.forward_one(1, &mut cache).unwrap();
    model.forward_one(2, &mut cache).unwrap();
    assert_eq!(cache.pos(), 2);
    cache.clear();
    assert_eq!(cache.pos(), 0);
    // After clear, decoding starts fresh and equals a single-token forward.
    let a = model.forward_one(3, &mut cache).unwrap();
    let mut fresh = LlamaCache::new(model.blocks.len());
    let b = model.forward_one(3, &mut fresh).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-6);
    }
}

#[test]
fn rmsnorm_reports_its_width() {
    assert_eq!(RmsNorm::new(vec![1.0; 3], 1e-5).dim(), 3);
}

#[test]
fn forward_one_and_score_from_and_attention_reject_bad_bounds() {
    let model = tiny_model();
    assert!(model.forward_one(1, &mut LlamaCache::new(0)).is_err());
    assert!(model
        .score_from(&[0, 1, model.cfg.vocab_size], 1, 2)
        .is_err());
    let l = Linear::without_bias(1, 1, vec![1.0]).unwrap();
    let bad = |nh, hd| {
        Attention::new(
            l.clone(),
            l.clone(),
            l.clone(),
            l.clone(),
            nh,
            1,
            hd,
            hd,
            1e4,
            RopeType::Norm,
        )
    };
    assert!(bad(0, 2).is_err() && bad(1, 0).is_err());
}
