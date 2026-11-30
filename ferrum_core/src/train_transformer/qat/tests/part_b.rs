use super::*;

#[test]
fn qat_snapshot_quantize_restore_cycle() {
    let mut rng = Rng::new(11);
    let mut net = TransformerNet::new(8, 4, 32, 2, 64, 1, &mut rng).unwrap();
    let masters = net.snapshot_weights();
    net.fake_quantize_weights();
    let quantized = net.snapshot_weights();
    // Quantization actually moved (large) weights off their fp32 values.
    assert!(
        masters.iter().zip(&quantized).any(|(m, q)| m != q),
        "fake quantization changed no weights"
    );
    // Snapping is idempotent — re-quantizing lands on the same grid (so
    // every value already sits on its row's int8 grid).
    net.fake_quantize_weights();
    assert_eq!(
        net.snapshot_weights(),
        quantized,
        "fake quantization is not idempotent"
    );
    // Restore must bring back the fp32 masters exactly.
    net.restore_weights(&masters);
    assert_eq!(net.snapshot_weights(), masters);
}

#[test]
fn qat_model_survives_int8_export_exactly() {
    use crate::loader::{from_bytes, to_bytes_quantized};
    use crate::meta::{ModelMetadata, Normalizer, TaskType};
    let mut rng = Rng::new(13);
    let mut net = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng).unwrap();
    net.set_qat(true);
    let tokens: Vec<usize> = (0..200).map(|i| i % 4).collect();
    let adam = Adam::new(0.01);
    for _ in 0..20 {
        train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    }
    let model = net.to_inference().unwrap();
    let meta = ModelMetadata {
        dataset_name: "qat".into(),
        task: TaskType::TransformerSLM,
        feature_names: vec![],
        feature_ranges: vec![],
        class_names: (0..4).map(|i| i.to_string()).collect(),
        target_name: "next".into(),
        target_range: [0.0, 4.0],
        input_dim: 4,
        output_dim: 4,
        tokenizer_state: String::new(),
    };
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let bytes = to_bytes_quantized(&model, &norm, &meta).unwrap();
    let (m2, _, _) = from_bytes(&bytes).unwrap();
    let x = Tensor::matrix(1, 4, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let before = model.forward(&x).unwrap();
    let after = m2.forward(&x).unwrap();
    // QAT trained on the exact grid the Q8_0 export uses, so the export is
    // lossless: the reloaded model reproduces the trained one bit for bit.
    assert_eq!(
        before.data, after.data,
        "int8 export of a QAT model drifted"
    );
}
