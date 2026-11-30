use super::*;

#[test]
fn absurd_context_or_batch_is_refused_before_training_allocates() {
    // Regression: --context 100000 asked the allocator for 160 GB (ctx^2 attention
    // scores) and aborted; a huge --batch likewise.
    let corpus = "abcde fghij ".repeat(12_000); // 144k chars
    let huge_ctx = TransformerConfig {
        context_len: 100_000,
        embed_dim: 8,
        num_heads: 1,
        num_blocks: 1,
        hidden_dim: 8,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    let e = GenerativeSLM::train_transformer_config(
        &corpus,
        &huge_ctx,
        &mut Rng::new(1),
        ignore_progress,
    )
    .err()
    .expect("must refuse");
    assert!(e.to_string().contains("training would need"), "{e}");
    let huge_batch = TransformerConfig {
        context_len: 512,
        embed_dim: 64,
        num_heads: 4,
        num_blocks: 4,
        hidden_dim: 256,
        batch_size: usize::MAX,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    let e = GenerativeSLM::train_transformer_config(
        &corpus,
        &huge_batch,
        &mut Rng::new(1),
        ignore_progress,
    )
    .err()
    .expect("must refuse");
    // Which guard fires depends on whether the free RAM is known (Linux) or not: the memory
    // gate says "training would need", the overflow check says "too large to train".
    let msg = e.to_string();
    assert!(
        msg.contains("training would need") || msg.contains("too large to train"),
        "{e}"
    );
}

#[test]
fn absurd_char_budgets_do_not_overflow() {
    // Regression: `num_chars * 8 + 64` wrapped (release) or panicked (debug) near usize::MAX.
    let slm = tiny_bpe_slm();
    let p = SamplingParams::with_temperature(0.0);
    // A stop string greedy decoding is known to produce ends each run early.
    let free = slm
        .generate_tokens("the cat", 40, &[], &p, &mut Rng::new(1))
        .unwrap();
    let stop: String = free.text.chars().skip(10).take(2).collect();
    assert_eq!(stop.chars().count(), 2, "{free:?}");
    for budget in [usize::MAX, usize::MAX / 8, usize::MAX / 8 + 1] {
        let out = slm
            .generate_until("the cat", budget, &stop, &p, &mut Rng::new(1))
            .unwrap();
        assert!(out.starts_with("the cat") && out.len() < 100, "{out:?}");
    }
    let g = slm
        .generate_tokens("the cat", usize::MAX, &[stop], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Stop);
}
