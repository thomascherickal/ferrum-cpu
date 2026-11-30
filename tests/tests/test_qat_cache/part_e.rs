use super::*;

#[test]
fn resume_continues_from_checkpoint_to_the_budget() {
    let ck = temp_model_path("resume");
    let ck_s = ck.to_str().unwrap().to_string();
    let half = TransformerConfig {
        max_tokens: 3 * 64, // 3 steps
        checkpoint_path: ck_s.clone(),
        checkpoint_every: 1,
        ..tiny_config()
    };
    GenerativeSLM::train_transformer_config(CORPUS, &half, &mut Rng::new(3), |_, _| {}).unwrap();
    assert_eq!(ckpt_steps(&ck), 3);

    // Resuming with a 7-step budget runs only the remaining 4 steps.
    let full = TransformerConfig {
        max_tokens: 7 * 64,
        resume: true,
        ..half.clone()
    };
    let mut losses = 0;
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &full, &mut Rng::new(99), |_, _| {
        losses += 1
    })
    .unwrap();
    assert_eq!(ckpt_steps(&ck), 7);
    // Step 3 is one step into epoch 2: finish it (1), then epoch 3 (2), then
    // 1 step of epoch 4 -- epoch boundaries line up with an uninterrupted run.
    assert_eq!(losses, 3, "1 + 2 + 1 steps = 3 epoch callbacks");
    assert!(slm.generate("the quic", 5, 0.7, &mut Rng::new(1)).is_ok());

    // A checkpoint from a different vocabulary is refused, not silently used.
    let bpe = TransformerConfig {
        vocab_size: 300,
        ..full
    };
    assert!(
        GenerativeSLM::train_transformer_config(BPE_CORPUS, &bpe, &mut Rng::new(4), |_, _| {})
            .is_err()
    );
    let _ = std::fs::remove_file(&ck);
}

#[test]
fn tokenizer_file_is_written_once_then_reused() {
    let tok = temp_model_path("tok");
    let cfg = TransformerConfig {
        epochs: 1,
        tokenizer_path: tok.to_str().unwrap().into(),
        ..tiny_bpe_config()
    };
    let a = GenerativeSLM::train_transformer_config(BPE_CORPUS, &cfg, &mut Rng::new(5), |_, _| {})
        .unwrap();
    let saved = std::fs::read(&tok).unwrap();
    assert_eq!(&saved[..4], b"GGUF", "tokenizer file is a GGUF container");
    let saved = ByteBpeTokenizer::from_gguf_bytes(&saved)
        .unwrap()
        .encode_state();
    assert_eq!(saved, a.meta.tokenizer_state);

    // Second run on different text reuses the saved merges instead of retraining.
    let b = GenerativeSLM::train_transformer_config(
        &BPE_CORPUS.to_uppercase(),
        &cfg,
        &mut Rng::new(6),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(b.meta.tokenizer_state, saved);
    let _ = std::fs::remove_file(&tok);
}

#[test]
fn tied_unquantized_cosine_config_trains() {
    let cfg = TransformerConfig {
        epochs: 4,
        qat: false,
        weight_tying: true,
        cosine_lr: true,
        warmup_steps: 2,
        grad_clip: 1.0,
        ..tiny_config()
    };
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &cfg, &mut Rng::new(7), |_, l| {
        assert!(l.is_finite())
    })
    .unwrap();
    assert!(slm.generate("the quic", 5, 0.7, &mut Rng::new(1)).is_ok());
}
