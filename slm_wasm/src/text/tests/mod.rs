use super::{GenParams, TextSlm};
use crate::test_support::{trained, trained_char};
use ferrum_core::{GenerativeSLM, Rng};

/// (library model, browser model) for f32 BPE, int8 BPE and f32 character-level.
fn models() -> Vec<(&'static str, GenerativeSLM, TextSlm)> {
    let mut v = Vec::new();
    for (name, (lib, bytes)) in [
        ("bpe-f32", trained(false)),
        ("bpe-int8", trained(true)),
        ("char-f32", trained_char()),
    ] {
        v.push((name, lib, TextSlm::from_bytes(&bytes).unwrap()));
    }
    v
}

fn params(max: usize, t: f32, k: usize, p: f32, r: f32, seed: u64, stop: &[&str]) -> GenParams {
    let stop = stop.iter().map(|s| s.to_string()).collect();
    GenParams::new(max, t, k, p, r, seed, stop).unwrap()
}

/// Everything `next_chunk` yields for a started generation.
fn pull_all(w: &mut TextSlm, prompt: &str, p: &GenParams) -> Vec<String> {
    w.start(prompt, p).unwrap();
    let mut chunks = Vec::new();
    while let Some(c) = w.next_chunk().unwrap() {
        chunks.push(c);
    }
    chunks
}

mod part_a;
mod part_b;
mod part_c;
