use super::*;

#[test]
fn head_has_no_bias() {
    let mut rng = Rng::new(9);
    let net = TransformerNet::new(40, 8, 16, 2, 32, 2, &mut rng).unwrap();
    // tok 640 + pos 128 + 2 blocks * 2224 + lnf 32 + head_w 640; no `+ vocab` bias term.
    assert_eq!(net.num_params(), 640 + 128 + 2 * 2224 + 32 + 640);
}

#[test]
fn to_inference_matches_trainable_forward() {
    let mut rng = Rng::new(21);
    let net = TransformerNet::new(6, 4, 8, 2, 12, 2, &mut rng).unwrap();
    let tokens = [0usize, 3, 1, 5];
    let (logits, _) = net.forward(&tokens).unwrap();

    let model = net.to_inference().unwrap();
    let ids: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
    let x = Tensor::matrix(1, 4, ids).unwrap();
    let out = model.forward(&x).unwrap(); // softmaxed [T, vocab]

    // Softmax the trainable logits and compare row by row.
    let probs = ops::softmax_rows(&logits).unwrap();
    assert_eq!(out.shape, probs.shape);
    for (a, b) in out.data.iter().zip(&probs.data) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn exported_model_roundtrips_gguf() {
    use crate::loader::{from_bytes, to_bytes};
    use crate::meta::{ModelMetadata, Normalizer, TaskType};
    let mut rng = Rng::new(33);
    let net = TransformerNet::new(6, 4, 8, 2, 12, 1, &mut rng).unwrap();
    let model = net.to_inference().unwrap();
    let meta = ModelMetadata {
        dataset_name: "t".into(),
        task: TaskType::TransformerSLM,
        feature_names: vec![],
        feature_ranges: vec![],
        class_names: (0..6).map(|i| i.to_string()).collect(),
        target_name: "next".into(),
        target_range: [0.0, 6.0],
        input_dim: 4,
        output_dim: 6,
        tokenizer_state: String::new(),
    };
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (m2, _, _) = from_bytes(&bytes).unwrap();
    let x = Tensor::matrix(1, 4, vec![0.0, 3.0, 1.0, 5.0]).unwrap();
    let a = model.forward(&x).unwrap();
    let b = m2.forward(&x).unwrap();
    for (p, q) in a.data.iter().zip(&b.data) {
        assert!((p - q).abs() < 1e-6);
    }
}
