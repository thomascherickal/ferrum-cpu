use super::*;

#[test]
fn training_is_deterministic_and_the_seed_matters() {
    let a = train(&cfg(3), 1);
    let b = train(&cfg(3), 1);
    assert_eq!(a.to_bytes().unwrap(), b.to_bytes().unwrap());
    assert_eq!(
        a.to_bytes_quantized().unwrap(),
        b.to_bytes_quantized().unwrap()
    );
    assert_ne!(a.to_bytes().unwrap(), train(&cfg(3), 2).to_bytes().unwrap());
    // The data-parallel trainer is reproducible for a fixed thread count too.
    let t = |seed| {
        GenerativeSLM::train_transformer_config_threaded(
            &corpus(),
            &cfg(3),
            2,
            &mut Rng::new(seed),
            |_, _| {},
        )
        .unwrap()
        .to_bytes()
        .unwrap()
    };
    assert_eq!(t(1), t(1));
}

#[test]
fn save_and_load_are_bit_identical_for_every_precision() {
    let t = Tmp::new("save");
    let m = train(&cfg(3), 1);
    assert_eq!(m.model.num_params(), 13696);

    // f32 keeps the in-memory weights exactly, so the loaded model behaves identically.
    m.save_f32(&t.s("f32.gguf")).unwrap();
    let f32m = GenerativeSLM::load(&t.s("f32.gguf")).unwrap();
    assert_eq!(fingerprint(&m), fingerprint(&f32m));

    // int8 is lossy against the f32 model but every load of the file is the same model.
    m.save(&t.s("int8.gguf")).unwrap();
    let (a, b) = (
        GenerativeSLM::load(&t.s("int8.gguf")).unwrap(),
        GenerativeSLM::from_vec(std::fs::read(t.s("int8.gguf")).unwrap()).unwrap(),
    );
    assert_eq!(fingerprint(&a), fingerprint(&b));
    // Saving what was loaded writes the same bytes (the quantization is idempotent).
    a.save(&t.s("int8_again.gguf")).unwrap();
    assert_eq!(
        std::fs::read(t.s("int8.gguf")).unwrap(),
        std::fs::read(t.s("int8_again.gguf")).unwrap()
    );

    m.save_int4(&t.s("int4.gguf")).unwrap();
    let i4 = GenerativeSLM::load(&t.s("int4.gguf")).unwrap();
    let (e8, e4, ef) = (
        a.evaluate(&corpus()).unwrap().perplexity,
        i4.evaluate(&corpus()).unwrap().perplexity,
        m.evaluate(&corpus()).unwrap().perplexity,
    );
    assert!(
        e4.is_finite() && (e4 / ef - 1.0).abs() < 0.2,
        "{e4} vs {ef}"
    );
    assert!((e8 / ef - 1.0).abs() < 0.2, "{e8} vs {ef}");
    let size = |n: &str| std::fs::metadata(t.s(n)).unwrap().len();
    assert!(size("int4.gguf") < size("int8.gguf") && size("int8.gguf") < size("f32.gguf"));
}

#[test]
fn evaluate_agrees_with_score_rolling_and_beats_the_uniform_baseline() {
    let m = train(&cfg(4), 1);
    let text = corpus();
    let ev = m.evaluate(&text).unwrap();
    let sc = m.score_rolling(&text).unwrap();
    assert_eq!(ev.num_predictions, sc.n_tokens);
    let ce = -sc.logprob / sc.n_tokens as f64;
    assert!(
        (ev.cross_entropy as f64 - ce).abs() < 1e-4,
        "{ev:?} vs {ce}"
    );
    assert!((ev.perplexity as f64 - ce.exp()).abs() < 1e-3 * ce.exp());
    assert!((ev.bits_per_token as f64 - ce / std::f64::consts::LN_2).abs() < 1e-4);
    assert!(ev.perplexity < m.meta.output_dim as f32, "{ev:?}");
    // More training helps on the training text.
    assert!(ev.cross_entropy < train(&cfg(1), 1).evaluate(&text).unwrap().cross_entropy);
    assert!(sc.logprob.is_finite() && sc.logprob < 0.0);
}
