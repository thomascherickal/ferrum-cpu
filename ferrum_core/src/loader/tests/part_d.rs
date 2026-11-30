use super::*;

#[test]
fn flatten_roundtrips() {
    let lin = Linear::new(
        8,
        3,
        (0..24).map(|i| i as f32 * 0.01).collect(),
        vec![0.0; 3],
    )
    .unwrap();
    let model = Sequential::new()
        .with(Box::new(Flatten::new()))
        .with(Box::new(lin));
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let (_, _, meta) = make_bundle();

    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");

    let (m2, _, _) = from_bytes(&bytes).unwrap();
    assert_eq!(m2.len(), 2);
    assert_eq!(m2.layers()[0].name(), "Flatten");
    let x = Tensor::matrix(2, 4, vec![0.1; 8]).unwrap(); // [2,4] → [1,8]
    let before = model.forward(&x).unwrap();
    let after = m2.forward(&x).unwrap();
    assert_eq!(before.shape, vec![1, 3]);
    for (a, b) in before.data.iter().zip(&after.data) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn to_bytes_unknown_layer_error() {
    let mut model = Sequential::new();
    model.push(Box::new(DummyLayer));
    // The stand-in layer passes its input through (it only lacks a serialised form).
    let x = Tensor::matrix(1, 2, vec![1.0, 2.0]).unwrap();
    assert_eq!(model.forward(&x).unwrap().data, x.data);
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let meta = ModelMetadata {
        dataset_name: "test".into(),
        task: TaskType::Classification,
        feature_names: vec![],
        feature_ranges: vec![],
        class_names: vec![],
        target_name: "".into(),
        target_range: [0.0, 0.0],
        input_dim: 0,
        output_dim: 0,
        tokenizer_state: String::new(),
    };
    assert!(matches!(
        to_bytes(&model, &norm, &meta),
        Err(InferError::Format(_))
    ));
}
