use super::*;

#[test]
fn bpe_fallback_path_stops_at_eos_stop_and_budget() {
    // Always EOS: nothing is generated.
    let eos_slm = constant_bpe_slm(|t| {
        let mut b = vec![0.0; t.vocab_size()];
        b[t.eos_id().unwrap()] = 30.0;
        b
    });
    let p = greedy();
    assert_eq!(
        eos_slm
            .generate_with("ab", 10, &p, &mut Rng::new(1))
            .unwrap(),
        "ab"
    );
    // Always the byte 'z': the budget bounds the run, stops cut it.
    let z_slm = constant_bpe_slm(|t| {
        let mut b = vec![0.0; t.vocab_size()];
        b[b'z' as usize] = 30.0;
        b
    });
    let mut streamed = String::new();
    let out = z_slm
        .generate_stream_with("ab", 5, &p, &mut Rng::new(1), |f| streamed.push_str(f))
        .unwrap();
    assert_eq!(out, "abzzzzz");
    assert_eq!(streamed, "zzzzz");
    assert_eq!(
        z_slm
            .generate_until("ab", 9, "zz", &p, &mut Rng::new(1))
            .unwrap(),
        "abzz"
    );
    assert_eq!(
        z_slm.generate_with("ab", 0, &p, &mut Rng::new(1)).unwrap(),
        "ab"
    );
}

#[test]
fn a_cancel_with_half_a_character_pending_drops_it_on_the_cached_bpe_path() {
    // "a" + the lead byte of "é" merge into one token, so a fragment can complete while
    // a half character stays pending; cancelling then must drop it, not flush U+FFFD.
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 2,
        vocab_size: 258,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(
        &"a\u{e9}".repeat(300),
        &cfg,
        &mut Rng::new(5),
        |_, _| {},
    )
    .unwrap();
    let tok = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state).unwrap();
    assert!(
        (256..tok.vocab_size()).any(|i| tok
            .token_bytes(i)
            .is_some_and(|b| b.len() > 1 && b.ends_with(&[0xC3]))),
        "the tokenizer must hold a token ending in a lead byte"
    );
    // The cancelled text must be a prefix of the uncancelled text from the same seed: a
    // placeholder flushed for the dropped half character would break that prefix.
    let sampling = SamplingParams::with_temperature(3.0);
    let mut cut = 0;
    for seed in 0..40u64 {
        let (p, flag) = cancellable(sampling.clone());
        let out = slm
            .generate_stream_with("", 100, &p, &mut Rng::new(seed), |frag| {
                // Cancel on an "a": half of those come from the merged "a"+lead-byte token.
                if frag == "a" {
                    flag.store(true, Ordering::Relaxed)
                }
            })
            .unwrap();
        let full = slm
            .generate_with("", 100, &sampling, &mut Rng::new(seed))
            .unwrap();
        assert!(full.starts_with(&out), "seed {seed}: {out:?} vs {full:?}");
        cut += usize::from(out != full);
    }
    assert!(cut > 0);
}
