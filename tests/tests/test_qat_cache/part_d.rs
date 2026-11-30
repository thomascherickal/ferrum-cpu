use super::*;

#[test]
fn quantized_save_outputs_stay_close_to_in_memory_model() {
    // QAT trains against int8-snapped weights, so the int8 file must behave
    // like the in-memory model: compare next-char probability rows.
    use ferrum_core::Tensor;
    let path = temp_model_path("quant_drift");
    let mut rng = Rng::new(8);
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &tiny_config(), &mut rng, |_, _| {})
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
        assert!(
            (p - q).abs() < 0.05,
            "int8 file drifted from trained model: {p} vs {q}"
        );
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn stride_sets_steps_per_epoch() {
    // CORPUS is 135 chars → 135 tokens, T=8: stride 1 has 127 windows (16
    // steps at batch 8); stride T has (135-9)/8+1 = 16 windows (2 steps).
    for (stride, expected) in [(1usize, 16u64), (0, 2), (8, 2)] {
        let ck = temp_model_path(&format!("stride{stride}"));
        let cfg = TransformerConfig {
            epochs: 1,
            window_stride: stride,
            checkpoint_path: ck.to_str().unwrap().into(),
            ..tiny_config()
        };
        GenerativeSLM::train_transformer_config(CORPUS, &cfg, &mut Rng::new(1), |_, _| {}).unwrap();
        assert_eq!(ckpt_steps(&ck), expected, "stride {stride}");
        let _ = std::fs::remove_file(&ck);
    }
}

#[test]
fn token_budget_stops_mid_epoch_and_ignores_epochs() {
    // 200 tokens / (batch 8 × T 8) = 4 steps (ceil), across epoch boundaries
    // (2 steps/epoch at stride T) and regardless of `epochs`.
    let ck = temp_model_path("budget");
    let mut epochs_seen = 0;
    let cfg = TransformerConfig {
        epochs: 1000,
        max_tokens: 200,
        checkpoint_path: ck.to_str().unwrap().into(),
        ..tiny_config()
    };
    GenerativeSLM::train_transformer_config(CORPUS, &cfg, &mut Rng::new(2), |_, _| {
        epochs_seen += 1
    })
    .unwrap();
    assert_eq!(ckpt_steps(&ck), 4);
    assert_eq!(epochs_seen, 2);
    let _ = std::fs::remove_file(&ck);
}
