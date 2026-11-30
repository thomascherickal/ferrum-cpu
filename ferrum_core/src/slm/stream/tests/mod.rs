use crate::rng::Rng;
use crate::slm::cached::FEEDS;
use crate::slm::config::TransformerConfig;
use crate::slm::generate::StopReason;
use crate::slm::sampling::SamplingParams;
use crate::slm::test_support::bias_only_slm;

use crate::slm::test_support::{
    cancellable, constant_bpe_slm, feeds, greedy, state_after_draws, tiny_bpe_slm, tiny_char_slm,
    tiny_eos_slm, tiny_utf8_slm,
};

use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;
use std::sync::atomic::Ordering;

/// One model per character-budget decode loop: BPE cached, char cached, char full-forward,
/// BPE full-forward.
fn every_loop() -> Vec<GenerativeSLM> {
    vec![
        tiny_bpe_slm(),
        tiny_char_slm(),
        bias_only_slm(),
        // Only `a`, `b` and `c` have mass: ASCII, one character per token.
        constant_bpe_slm(|t| {
            let mut b = vec![0.0; t.vocab_size()];
            b[b'a' as usize..=b'c' as usize].fill(30.0);
            b
        }),
    ]
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
