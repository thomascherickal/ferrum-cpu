//! End-to-end EOS behaviour: the `<|endoftext|>` document separator must train as the EOS token
//! (never as literal text) and generation must stop at it in Ferrum and in llama.cpp.

use ferrum_core::{
    from_gguf, to_gguf, ByteBpeTokenizer, GenerativeSLM, QPrec, Rng, SamplingParams,
    TransformerConfig,
};

use std::path::Path;

fn corpus() -> String {
    (0..20)
        .map(|i| format!("The cat sat on mat {}.", i % 4))
        .collect::<Vec<_>>()
        .join("\n<|endoftext|>\n")
}

use std::sync::OnceLock;

static MODEL_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

fn train() -> GenerativeSLM {
    let bytes = MODEL_BYTES.get_or_init(|| {
        let cfg = TransformerConfig {
            context_len: 16,
            embed_dim: 16,
            num_heads: 2,
            num_blocks: 1,
            hidden_dim: 32,
            epochs: 20,
            lr: 0.02,
            batch_size: 8,
            vocab_size: 300,
            ..TransformerConfig::default()
        };
        GenerativeSLM::train_transformer_config(&corpus(), &cfg, &mut Rng::new(7), |_, _| {})
            .unwrap()
            .to_bytes()
            .unwrap()
    });
    GenerativeSLM::from_bytes(bytes).unwrap()
}

mod part_a;
mod part_b;
