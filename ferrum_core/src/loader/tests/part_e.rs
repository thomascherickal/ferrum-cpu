use super::*;

#[test]
fn layernorm_and_transformerblock_roundtrip() {
    let context_len = 4;
    let num_heads = 2;
    let embedding_dim = 8;
    let hidden_dim = 16;
    let c = embedding_dim;
    let h = hidden_dim;

    let ln = LayerNorm::new(embedding_dim, vec![1.0; c], vec![0.0; c]).unwrap();
    let tb = TransformerBlock::new(
        context_len,
        num_heads,
        embedding_dim,
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * h],
        vec![0.0; h],
        vec![0.1; h * c],
        vec![0.0; c],
    )
    .unwrap();

    let mut model = Sequential::new();
    model.push(Box::new(ln));
    model.push(Box::new(tb));

    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let meta = ModelMetadata {
        dataset_name: "tb_test".into(),
        task: TaskType::TransformerSLM,
        feature_names: vec![],
        feature_ranges: vec![],
        class_names: vec![],
        target_name: "".into(),
        target_range: [0.0, 0.0],
        input_dim: embedding_dim,
        output_dim: embedding_dim,
        tokenizer_state: String::new(),
    };

    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (m2, _, m2meta) = from_bytes(&bytes).unwrap();
    assert_eq!(m2.len(), 2);
    assert_eq!(m2meta.task, TaskType::TransformerSLM);

    let input = Tensor::matrix(4, embedding_dim, vec![0.5; 4 * embedding_dim]).unwrap();
    let out1 = model.forward(&input).unwrap();
    let out2 = m2.forward(&input).unwrap();
    for (a, b) in out1.data.iter().zip(&out2.data) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn f32_gguf_roundtrip_is_exact() {
    let slm = trained_slm(false);
    let bytes = to_gguf(&slm.model, &slm.norm, &slm.meta, QPrec::F32).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(arch(&bytes), "gpt2");
    let (m2, n2, meta2) = from_gguf(&bytes).unwrap();
    assert_eq!(fwd(&slm.model, &slm.meta), fwd(&m2, &meta2));
    assert_eq!(
        meta2.to_json(),
        slm.meta.to_json(),
        "tokenizer state survives"
    );
    assert_eq!(n2.encode(), "");
    assert_eq!(gguf_quant(&bytes).unwrap(), "f32");
}
