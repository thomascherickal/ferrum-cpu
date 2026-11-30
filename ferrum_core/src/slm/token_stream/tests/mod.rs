use crate::rng::Rng;
use crate::slm::generate::StopReason;
use crate::slm::sampling::SamplingParams;

use crate::slm::test_support::{
    bias_only_slm, cancellable, state_after_draws, tiny_bpe_slm, tiny_char_slm, tiny_eos_slm,
    tiny_utf8_slm,
};

use crate::slm::GenerativeSLM;
use std::sync::atomic::Ordering;

/// Pull a whole stream: the fragments and the final generation.
fn pull(
    m: &GenerativeSLM,
    prompt: &str,
    max: usize,
    stops: &[String],
    p: &SamplingParams,
    seed: u64,
) -> (Vec<String>, crate::slm::Generation) {
    let mut rng = Rng::new(seed);
    let mut s = m.token_stream(prompt, max, stops, p).unwrap();
    let mut frags = Vec::new();
    while let Some(f) = m.stream_next(&mut s, &mut rng).unwrap() {
        frags.push(f);
    }
    assert!(s.is_done());
    assert_eq!(m.stream_next(&mut s, &mut rng).unwrap(), None, "stays done");
    (frags, s.into_generation())
}

/// The token-level loop with a flag that `on_text` sets after `k` callbacks.
fn tokens_cancelled_after(
    m: &GenerativeSLM,
    prompt: &str,
    k: usize,
    stops: &[String],
    seed: u64,
) -> (crate::slm::Generation, String, u64) {
    let (p, flag) = cancellable(SamplingParams::default());
    let mut rng = Rng::new(seed);
    let (mut calls, mut streamed) = (0, String::new());
    let g = m
        .generate_tokens_with(prompt, 50, stops, &p, &mut rng, &mut |f| {
            streamed.push_str(f);
            calls += 1;
            if calls >= k {
                flag.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
    (g, streamed, rng.state())
}

mod part_a;
mod part_b;
