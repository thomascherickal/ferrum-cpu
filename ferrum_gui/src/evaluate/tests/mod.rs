use super::*;
use ferrum_core::{Rng, TransformerConfig};

fn scratch(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gui_eval_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tiny_model(dir: &std::path::Path) -> String {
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
    let slm = GenerativeSLM::train_transformer_config_threaded(
        &corpus,
        &cfg,
        1,
        &mut Rng::new(3),
        |_, _| {},
    )
    .unwrap();
    let path = dir.join("m.gguf").to_string_lossy().into_owned();
    slm.save(&path).unwrap();
    path
}

fn params(model: &str) -> EvalParams {
    serde_json::from_value(serde_json::json!({
        "modelPath": model, "text": "the lazy dog. the quick brown fox.", "textPath": null
    }))
    .unwrap()
}

mod part_a;
mod part_b;
