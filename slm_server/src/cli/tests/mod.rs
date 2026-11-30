use super::*;
use ferrum_core::{GenerativeSLM, Rng, TransformerConfig};

/// Config-returning view of the real `parse_args` (`--help` becomes Err("help")).
fn parse_args(args: &[String]) -> Result<Config, String> {
    match super::parse_args(args)? {
        Parsed::Run(c) => Ok(c),
        Parsed::Help => Err("help".into()),
        Parsed::Version => Err("version".into()),
    }
}

fn a(s: &[&str]) -> Vec<String> {
    s.iter().map(|x| x.to_string()).collect()
}

fn model_file(name: &str) -> String {
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    let m = GenerativeSLM::train_transformer_config(
        &"abc ".repeat(40),
        &cfg,
        &mut Rng::new(1),
        |_, _| {},
    )
    .unwrap();
    let p = std::env::temp_dir().join(format!("ferrum-serve-{}-{name}", std::process::id()));
    std::fs::write(&p, m.to_bytes_quantized().unwrap()).unwrap();
    p.to_string_lossy().into_owned()
}

fn cfg(model: String, host: &str, port: u16) -> Config {
    Config {
        model,
        host: host.into(),
        port,
        ..Config::default()
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
