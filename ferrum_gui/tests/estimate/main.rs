//! Integration tests for `estimate_job`'s window-free core: real files, the
//! live hardware, tiny models. No display or Tauri runtime needed.

#[path = "../../src/test_support/mod.rs"]
mod test_support;

use ferrum_core::{GenerativeSLM, Rng, TransformerConfig};
use ferrum_gui_lib::estimate::{Estimate, JobKind, JobParams};
use ferrum_gui_lib::estimate_cmd::{estimate_now, gguf_facts, slm_facts};
use std::path::PathBuf;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ferrum_est_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const TEXT: &str = "the quick brown fox jumps over the lazy dog. a stitch in time saves nine. ";

fn tiny_slm(dir: &Dir) -> String {
    let corpus = TEXT.repeat(40);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        vocab_size: 300,
        epochs: 1,
        batch_size: 8,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config_threaded(
        &corpus,
        &cfg,
        1,
        &mut Rng::new(1),
        |_, _| {},
    )
    .unwrap();
    let path = dir.path("tiny.gguf");
    slm.save(&path).unwrap();
    path
}

fn run(kind: JobKind, p: JobParams) -> Estimate {
    estimate_now(kind, p, None)
}

fn tiny_train() -> JobParams {
    JobParams {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 1,
        batch_size: 8,
        corpus_bytes: Some(3000),
        ..JobParams::default()
    }
}

mod part_a;
mod part_b;
mod part_c;
