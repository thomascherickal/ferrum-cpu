use super::*;

pub(in super::super) fn make_bundle() -> (Sequential, Normalizer, ModelMetadata) {
    let l1 = Linear::new(
        4,
        8,
        (0..32).map(|i| i as f32 * 0.01).collect(),
        vec![0.0; 8],
    )
    .unwrap();
    let l2 = Linear::new(
        8,
        3,
        (0..24).map(|i| i as f32 * -0.01).collect(),
        vec![0.1; 3],
    )
    .unwrap();
    let model = Sequential::new()
        .with(Box::new(l1))
        .with(Box::new(ActivationLayer::new(Activation::ReLU)))
        .with(Box::new(l2))
        .with(Box::new(ActivationLayer::new(Activation::Softmax)));
    let norm = Normalizer {
        means: vec![5.8, 3.1, 3.7, 1.2],
        stds: vec![0.8, 0.4, 1.7, 0.8],
    };
    let meta = ModelMetadata {
        dataset_name: "test".into(),
        task: TaskType::Classification,
        feature_names: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        feature_ranges: vec![[0.0, 10.0]; 4],
        class_names: vec!["X".into(), "Y".into(), "Z".into()],
        target_name: "".into(),
        target_range: [0.0, 2.0],
        input_dim: 4,
        output_dim: 3,
        tokenizer_state: String::new(),
    };
    (model, norm, meta)
}

/// A transformer bundle whose matrices are ≥ QUANT_MIN_LEN, so int4/int8
/// quantization actually engages (the small `make_embedding_bundle` stays
/// f32). `Embedding → TransformerBlock → LayerNorm → Linear(head) → Softmax`.
pub(in super::super) fn make_embedding_bundle_big() -> (Sequential, Normalizer, ModelMetadata) {
    let vocab = 10usize;
    let ctx = 4usize;
    let dim = 64usize;
    let heads = 4usize;
    let hidden = 128usize;
    let f = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * s).sin() * 0.2).collect() };
    let emb = Embedding::new(vocab, ctx, dim, f(vocab * dim, 0.01), f(ctx * dim, 0.02)).unwrap();
    let tb = TransformerBlock::new(
        ctx,
        heads,
        dim,
        vec![1.0; dim],
        vec![0.0; dim],
        f(dim * dim, 0.013),
        vec![0.0; dim],
        f(dim * dim, 0.017),
        vec![0.0; dim],
        f(dim * dim, 0.019),
        vec![0.0; dim],
        f(dim * dim, 0.023),
        vec![0.0; dim],
        vec![1.0; dim],
        vec![0.0; dim],
        f(dim * hidden, 0.007),
        vec![0.0; hidden],
        f(hidden * dim, 0.009),
        vec![0.0; dim],
    )
    .unwrap();
    let lnf = LayerNorm::new(dim, vec![1.0; dim], vec![0.0; dim]).unwrap();
    let head = Linear::new(dim, vocab, f(dim * vocab, 0.005), vec![0.0; vocab]).unwrap();
    let model = Sequential::new()
        .with(Box::new(emb))
        .with(Box::new(tb))
        .with(Box::new(lnf))
        .with(Box::new(head))
        .with(Box::new(ActivationLayer::new(Activation::Softmax)));
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let meta = ModelMetadata {
        dataset_name: "big".into(),
        task: TaskType::TransformerSLM,
        feature_names: (0..ctx).map(|i| format!("c_{i}")).collect(),
        feature_ranges: vec![[0.0, vocab as f32]; ctx],
        class_names: (0..vocab).map(|i| format!("{i:x}")).collect(),
        target_name: "next".into(),
        target_range: [0.0, vocab as f32],
        input_dim: ctx,
        output_dim: vocab,
        tokenizer_state: String::new(),
    };
    (model, norm, meta)
}
