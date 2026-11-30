use super::*;

pub(in super::super) fn make_embedding_bundle() -> (Sequential, Normalizer, ModelMetadata) {
    let vocab_size = 5;
    let max_seq_len = 4;
    let embedding_dim = 8;
    let emb = Embedding::new(
        vocab_size,
        max_seq_len,
        embedding_dim,
        (0..vocab_size * embedding_dim)
            .map(|i| i as f32 * 0.1)
            .collect(),
        (0..max_seq_len * embedding_dim)
            .map(|i| i as f32 * 0.01)
            .collect(),
    )
    .unwrap();
    let lm_head = Linear::new(
        embedding_dim,
        vocab_size,
        (0..embedding_dim * vocab_size)
            .map(|i| i as f32 * 0.01)
            .collect(),
        vec![0.0; vocab_size],
    )
    .unwrap();
    let model = Sequential::new()
        .with(Box::new(emb))
        .with(Box::new(ActivationLayer::new(Activation::Softmax)))
        .with(Box::new(lm_head));
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let vocab: Vec<String> = "abcde".chars().map(|c| c.to_string()).collect();
    let meta = ModelMetadata {
        dataset_name: "tiny_slm".into(),
        task: TaskType::TransformerSLM,
        feature_names: (0..max_seq_len).map(|i| format!("c_{i}")).collect(),
        feature_ranges: vec![[0.0, vocab_size as f32]; max_seq_len],
        class_names: vocab,
        target_name: "next_char".into(),
        target_range: [0.0, vocab_size as f32],
        input_dim: max_seq_len,
        output_dim: vocab_size,
        tokenizer_state: String::new(),
    };
    (model, norm, meta)
}

#[derive(Debug)]
pub(in super::super) struct DummyLayer;

impl crate::layer::Layer for DummyLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn name(&self) -> String {
        "DummyLayer".to_string()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(in super::super) fn gguf_corpus() -> String {
    let words = [
        "the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "far", "away", "home",
    ];
    (0..600)
        .map(|i| {
            let end = if i % 4 == 3 { ". " } else { " " };
            format!(
                "{} {} {} {}{end}",
                words[i % 12],
                words[(i * 7 + 3) % 12],
                i % 50,
                words[(i * 5 + 1) % 12]
            )
        })
        .collect()
}

/// Distinct, deterministic parameter values (a swapped tensor shows up).
pub(in super::super) fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31 + seed * 977) as f32 * 0.137).sin() * 0.3)
        .collect()
}
