use super::*;
use ferrum_core::TransformerConfig;

fn tiny_bpe() -> GenerativeSLM {
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(40);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 2,
        lr: 0.01,
        batch_size: 8,
        vocab_size: 300,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config_threaded(&corpus, &cfg, 1, &mut Rng::new(3), |_, _| {})
        .unwrap()
}

fn gen_params(seed_text: &str) -> GenParams {
    serde_json::from_value(serde_json::json!({
        "modelPath": "m", "seedText": seed_text, "numChars": 60, "temp": 0.8,
        "genSeed": 5, "stream": false, "verbose": false
    }))
    .unwrap()
}

fn generate_with_gui(slm: &GenerativeSLM, p: &GenParams) -> (String, String) {
    let mut streamed = String::new();
    let (out, stopped) = run_generation(slm, p, &|| false, &mut |f| streamed.push_str(f)).unwrap();
    assert!(!stopped);
    (out, streamed)
}

mod part_a;
mod part_b;
