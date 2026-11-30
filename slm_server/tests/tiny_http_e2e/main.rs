//! A tiny trained model served by the real `ferrum-serve` binary over TCP: every route is
//! checked against the library on the same model file, plus the numeric limit flags and a clean
//! SIGINT shutdown.

#[path = "../common/mod.rs"]
mod common;

use common::{assert_graceful, http, sigint_and_wait, spawn, BIN};
use ferrum_core::{GenerativeSLM, Rng, SamplingParams, TransformerConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::process::Command;

/// A model file in the temp dir, removed on drop.
struct ModelFile {
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Drop for ModelFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl ModelFile {
    /// Train a BPE model (vocab 270, 2 blocks, context 16) with the library and save it.
    fn new(tag: &str) -> ModelFile {
        let cfg = TransformerConfig {
            context_len: 16,
            embed_dim: 16,
            num_heads: 2,
            num_blocks: 2,
            hidden_dim: 32,
            epochs: 3,
            vocab_size: 270,
            ..TransformerConfig::default()
        };
        let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(20);
        let m = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(3), |_, _| {})
            .unwrap();
        let bytes = m.to_bytes_quantized().unwrap();
        let path = std::env::temp_dir().join(format!(
            "ferrum-serve-tiny-{}-{tag}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        ModelFile { path, bytes }
    }

    /// The model exactly as the server loads it.
    fn reference(&self) -> GenerativeSLM {
        GenerativeSLM::from_bytes(&self.bytes).unwrap()
    }
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|_| panic!("not JSON: {body:?}"))
}

fn post(addr: &str, path: &str, body: &Value) -> (u16, Value) {
    let (s, b) = http(addr, "POST", path, &body.to_string());
    (s, json_of(&b))
}

fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    }
}

mod part_a;
mod part_b;
mod part_c;
