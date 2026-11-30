use super::*;

#[test]
fn scaled_model_cached_decode_matches_full_forward() {
    let mut model = tiny_model();
    let tokens = [3usize, 7, 1, 9, 4, 0];
    let plain = model.forward_tokens(&tokens).unwrap();
    model.set_rope_scaling(scaled(&[1.0, 4.0], 2.0)).unwrap();
    let full = model.forward_tokens(&tokens).unwrap();
    assert_ne!(plain.data, full.data, "scaling changed nothing");
    let vocab = model.cfg.vocab_size;
    let mut cache = LlamaCache::new(model.blocks.len());
    for (t, &tok) in tokens.iter().enumerate() {
        let logits = model.forward_one(tok, &mut cache).unwrap();
        for (v, &got) in logits.iter().enumerate() {
            let want = full.data[t * vocab + v];
            assert!((got - want).abs() < 1e-3, "t{t} v{v}: {got} vs {want}");
        }
    }
}

#[test]
fn generate_cancellable_matches_generate_and_stops_when_asked() {
    use std::cell::Cell;
    let model = tiny_model();
    let params = SamplingParams::with_temperature(0.8);
    let plain = model
        .generate(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7))
        .unwrap();
    let never = model
        .generate_cancellable(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7), &|| false)
        .unwrap();
    assert_eq!(plain, never);
    // Cancelled after the prompt (3 polls) and 4 sampled tokens: those 4 are kept, a prefix.
    let polls = Cell::new(0);
    let part = model
        .generate_cancellable(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7), &|| {
            polls.set(polls.get() + 1);
            polls.get() > 3 + 4
        })
        .unwrap();
    assert_eq!(part, plain[..4]);
    // Cancelled while reading the prompt: nothing generated.
    let none = model
        .generate_cancellable(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7), &|| true)
        .unwrap();
    assert!(none.is_empty());
    // The params' own cancel flag stops it too.
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let flagged = SamplingParams {
        cancel: Some(flag),
        ..params
    };
    let mut rng = Rng::new(7);
    let out = model
        .generate(&[1, 2, 3], 10, &flagged, &[], &mut rng)
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(rng.state(), Rng::new(7).state());
}
