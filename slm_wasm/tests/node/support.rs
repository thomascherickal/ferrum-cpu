use ferrum_core::{
    ByteBpeTokenizer, GenerativeSLM, ModelMetadata, Normalizer, Rng, SamplingParams, TaskType,
    TransformerNet,
};

/// A tiny int8 BPE model (as the browser would fetch it) and the library view of the same bytes.
/// Not trained: training reads the clock, which wasm32-unknown-unknown does not have. The BPE
/// merges are learned from a fixed corpus and the transformer keeps its seeded random weights,
/// which is all these tests need (the API, not the quality).
pub(crate) fn model() -> (Vec<u8>, GenerativeSLM) {
    let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(20);
    let tok = ByteBpeTokenizer::train(&corpus, 280).unwrap();
    let net = TransformerNet::new(tok.vocab_size(), 16, 16, 2, 32, 2, &mut Rng::new(3)).unwrap();
    let meta = ModelMetadata {
        dataset_name: "slm_wasm node test".into(),
        task: TaskType::TransformerSLM,
        feature_names: (0..16).map(|i| format!("c_{i}")).collect(),
        feature_ranges: vec![[0.0, tok.vocab_size() as f32]; 16],
        class_names: Vec::new(),
        target_name: "next_char".into(),
        target_range: [0.0, tok.vocab_size() as f32],
        input_dim: 16,
        output_dim: tok.vocab_size(),
        tokenizer_state: tok.encode_state(),
    };
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let m = GenerativeSLM::new(net.to_inference().unwrap(), norm, meta);
    let bytes = m.to_bytes_quantized().unwrap();
    let lib = GenerativeSLM::from_bytes(&bytes).unwrap();
    (bytes, lib)
}

pub(crate) fn sampling(t: f32, k: usize, p: f32) -> SamplingParams {
    SamplingParams {
        temperature: t,
        top_k: k,
        top_p: p,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    }
}
