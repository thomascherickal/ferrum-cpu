use super::*;

#[test]
fn bpe_short_seed_is_left_padded_not_rejected() {
    // A seed shorter than the context window still generates: the KV-cached
    // transformer path primes a partial window (positions 0..len), and the
    // embedded-MLP fallback left-pads the token context. Either way a short
    // prompt is accepted rather than rejected.
    let mut rng = Rng::new(303);
    let slm = GenerativeSLM::train_transformer_config(
        BPE_CORPUS,
        &tiny_bpe_config(),
        &mut rng,
        |_, _| {},
    )
    .unwrap();
    let out = slm.generate("the", 8, 0.5, &mut Rng::new(1)).unwrap();
    assert!(out.starts_with("the"));
    assert!(out.chars().count() >= "the".chars().count());
}

#[test]
fn bpe_save_load_roundtrips_and_is_deterministic() {
    let path = temp_model_path("bpe_save_load");
    let mut rng = Rng::new(404);
    let slm = GenerativeSLM::train_transformer_config(
        BPE_CORPUS,
        &tiny_bpe_config(),
        &mut rng,
        |_, _| {},
    )
    .unwrap();
    slm.save(path.to_str().unwrap()).unwrap();

    // Saved file is int8 GGUF (QAT path), exactly like char models.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(ferrum_core::loader::gguf_quant(&bytes).unwrap(), "int8");

    let loaded = GenerativeSLM::load(path.to_str().unwrap()).unwrap();
    // The tokenizer survives serialization.
    assert_eq!(loaded.meta.tokenizer_state, slm.meta.tokenizer_state);
    assert_eq!(loaded.meta.output_dim, slm.meta.output_dim);

    // Generation from the reloaded model is deterministic for a fixed seed and
    // matches the in-memory model (int8 QAT means the file behaves identically).
    let a = slm
        .generate("the quick brown", 12, 0.7, &mut Rng::new(9))
        .unwrap();
    let b = loaded
        .generate("the quick brown", 12, 0.7, &mut Rng::new(9))
        .unwrap();
    assert_eq!(a, b, "reloaded BPE model must generate identically");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn bpe_quantized_outputs_track_in_memory_model() {
    use ferrum_core::Tensor;
    let path = temp_model_path("bpe_quant_drift");
    let mut rng = Rng::new(505);
    let slm = GenerativeSLM::train_transformer_config(
        BPE_CORPUS,
        &tiny_bpe_config(),
        &mut rng,
        |_, _| {},
    )
    .unwrap();
    slm.save(path.to_str().unwrap()).unwrap();
    let loaded = GenerativeSLM::load(path.to_str().unwrap()).unwrap();

    let ctx = slm.meta.input_dim;
    let ids: Vec<f32> = (0..ctx).map(|i| (i % slm.meta.output_dim) as f32).collect();
    let x = Tensor::matrix(1, ctx, ids).unwrap();
    let a = slm.model.forward(&x).unwrap();
    let b = loaded.model.forward(&x).unwrap();
    assert_eq!(a.shape, b.shape);
    for (p, q) in a.data.iter().zip(&b.data) {
        assert!((p - q).abs() < 0.05, "int8 BPE file drifted: {p} vs {q}");
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn bpe_vocab_below_256_is_rejected() {
    // 1..256 is invalid: the byte base vocabulary is irreducible.
    let mut rng = Rng::new(606);
    let cfg = TransformerConfig {
        vocab_size: 100,
        ..tiny_config()
    };
    assert!(GenerativeSLM::train_transformer_config(CORPUS, &cfg, &mut rng, |_, _| {}).is_err());
}
