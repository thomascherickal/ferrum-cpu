use super::*;

/// The layers and metadata of a hand-built (untrained) text model: vocab 10, context 8, one block.
#[allow(clippy::type_complexity)]
pub fn hand_made() -> (
    Embedding,
    TransformerBlock,
    LayerNorm,
    Linear,
    Normalizer,
    ModelMetadata,
) {
    let vocab_size = 10;
    let context_len = 8;
    let embed_dim = 16;
    let num_heads = 2;
    let hidden_dim = 32;
    let mut rng = Rng::new(99);
    let scale = (1.0 / embed_dim as f32).sqrt();

    let emb = Embedding::new(
        vocab_size,
        context_len,
        embed_dim,
        (0..vocab_size * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        (0..context_len * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
    )
    .unwrap();

    let tb = TransformerBlock::new(
        context_len,
        num_heads,
        embed_dim,
        vec![1.0; embed_dim],
        vec![0.0; embed_dim],
        (0..embed_dim * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; embed_dim],
        (0..embed_dim * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; embed_dim],
        (0..embed_dim * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; embed_dim],
        (0..embed_dim * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; embed_dim],
        vec![1.0; embed_dim],
        vec![0.0; embed_dim],
        (0..embed_dim * hidden_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; hidden_dim],
        (0..hidden_dim * embed_dim)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; embed_dim],
    )
    .unwrap();

    let ln_final = LayerNorm::new(embed_dim, vec![1.0; embed_dim], vec![0.0; embed_dim]).unwrap();
    let lm_head = Linear::new(
        embed_dim,
        vocab_size,
        (0..embed_dim * vocab_size)
            .map(|_| rng.next_normal() * scale)
            .collect(),
        vec![0.0; vocab_size],
    )
    .unwrap();

    let vocab_strs: Vec<String> = (0..vocab_size)
        .map(|i| ((b'a' + i as u8) as char).to_string())
        .collect();
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let meta = ModelMetadata {
        dataset_name: "slm_test".into(),
        task: TaskType::TransformerSLM,
        feature_names: (0..context_len).map(|i| format!("c_{i}")).collect(),
        feature_ranges: vec![[0.0, vocab_size as f32]; context_len],
        class_names: vocab_strs,
        target_name: "next_char".into(),
        target_range: [0.0, vocab_size as f32],
        input_dim: context_len,
        output_dim: vocab_size,
        tokenizer_state: String::new(),
    };
    (emb, tb, ln_final, lm_head, norm, meta)
}
