//! Regression test: the estimates stay in the right ballpark of real wall
//! times on tiny models. The band is deliberately very generous (0.05x to 20x,
//! on a floor of 10 ms because milliseconds are noise); it exists to catch an
//! order-of-magnitude mistake in a constant or a formula, not to benchmark.

#[path = "../../src/test_support/mod.rs"]
mod test_support;

use ferrum_core::{
    Adam, GenerativeSLM, Gguf, LlamaTrainer, Rng, SamplingParams, TransformerConfig,
};

use ferrum_gui_lib::estimate::{Estimate, JobKind, JobParams};
use ferrum_gui_lib::estimate_cmd::estimate_now;
use std::time::Instant;

const TEXT: &str = "the quick brown fox jumps over the lazy dog. a stitch in time saves nine. \
                    all that glitters is not gold, but a rolling stone gathers no moss. ";

fn corpus_3kb() -> String {
    TEXT.repeat(3000 / TEXT.len() + 1)[..3000].to_string()
}

fn secs(e: &Estimate) -> f64 {
    e.seconds.expect("the estimate has a time")
}

/// The estimate must be within 0.05x..20x of the measured time (floor 10 ms).
fn assert_in_band(what: &str, estimated: f64, measured: f64) {
    let m = measured.max(0.01);
    let ratio = estimated / m;
    println!(
        "REGRESSION {what}: estimated {estimated:.4} s, measured {measured:.4} s, ratio {ratio:.2}"
    );
    assert!(
        (0.05..=20.0).contains(&ratio),
        "{what}: estimated {estimated:.4} s vs measured {measured:.4} s (ratio {ratio:.2})"
    );
}

struct Dir(std::path::PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(tag: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("ferrum_reg_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

fn cfg(epochs: usize) -> TransformerConfig {
    TransformerConfig {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        vocab_size: 300,
        epochs,
        batch_size: 8,
        lr: 0.01,
        ..TransformerConfig::default()
    }
}

fn train_params(corpus_path: &str, epochs: usize) -> JobParams {
    JobParams {
        corpus_path: corpus_path.into(),
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        vocab_size: 300,
        epochs,
        batch_size: 8,
        threads: 1,
        ..JobParams::default()
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
