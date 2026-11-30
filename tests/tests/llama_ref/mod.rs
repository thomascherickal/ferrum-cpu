//! Shared by the llama scoring tests: the synthetic tiny llama (2 layers, dim 8, vocab 10,
//! context 16) and an obviously-correct reference log-probability.
#![allow(dead_code)]
#[path = "../synth/mod.rs"]
mod synth;

use ferrum_core::{Gguf, LlamaModel};

pub fn model() -> LlamaModel {
    Gguf::parse(synth::synth_llama())
        .unwrap()
        .load_llama_prec(None)
        .unwrap()
}

/// ln p(ids[i] | ids[start..i]) for each `(i, start)`: one forward per target (the
/// obviously-correct reference).
pub fn manual(m: &LlamaModel, ids: &[usize], targets: &[(usize, usize)]) -> f64 {
    let v = m.cfg.vocab_size;
    targets
        .iter()
        .map(|&(i, start)| {
            let logits = m.forward_tokens(&ids[start..i]).unwrap();
            let row = &logits.data[(i - start - 1) * v..(i - start) * v];
            let max = row.iter().copied().fold(f32::MIN, f32::max) as f64;
            let z: f64 = row.iter().map(|&x| (x as f64 - max).exp()).sum();
            row[ids[i]] as f64 - max - z.ln()
        })
        .sum()
}
