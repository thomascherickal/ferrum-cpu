use super::*;

/// Early stopping halts training once validation stops improving for
/// `patience` epochs (here the periodic corpus's val loss converges), so the
/// run ends well before the generous epoch budget.
#[test]
fn validated_training_early_stops_on_plateau() {
    let corpus: String = "abcd".repeat(80);
    let vcfg = ValidationConfig {
        val_fraction: 0.2,
        patience: 3,
    };
    let mut count = 0usize;
    let mut rng = Rng::new(3);
    let _ = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &t5_cfg(3000),
        1,
        &vcfg,
        &mut rng,
        |_| count += 1,
    )
    .unwrap();
    assert!(
        count < 3000,
        "early stopping never triggered (ran {count} epochs)"
    );
    assert!(
        count >= 4,
        "must run at least patience+1 epochs (ran {count})"
    );
}

#[test]
fn validated_training_rejects_bad_fraction() {
    let mut rng = Rng::new(1);
    // The last fraction is valid: it makes the run reach the callback.
    for f in [0.0f32, 1.0, -0.1, 1.5, 0.25] {
        let vcfg = ValidationConfig {
            val_fraction: f,
            patience: 0,
        };
        let r = GenerativeSLM::train_transformer_config_validated(
            &"abcd".repeat(20),
            &t5_cfg(2),
            1,
            &vcfg,
            &mut rng,
            ignore_validation,
        );
        assert_eq!(r.is_err(), f != 0.25, "val_fraction {f}");
    }
}

#[test]
fn validated_training_refuses_an_absurd_batch() {
    // Regression shape of the non-validated test: ctx^2 attention scores cannot fit.
    let cfg = TransformerConfig {
        context_len: 100_000,
        ..t5_cfg(1)
    };
    let e = GenerativeSLM::train_transformer_config_validated(
        &"abcde fghij ".repeat(12_000),
        &cfg,
        1,
        &ValidationConfig::default(),
        &mut Rng::new(1),
        ignore_validation,
    )
    .err()
    .expect("must refuse");
    assert!(e.to_string().contains("training would need"), "{e}");
}

#[test]
fn training_on_docs_registers_eos_and_bos_uses_it() {
    let corpus = "the cat sat.<|endoftext|>the dog ran.<|endoftext|>".repeat(30);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 280,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(2), |_, _| {})
        .unwrap();
    let tok = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state).unwrap();
    assert_eq!(slm.bos_id(), tok.eos_id().unwrap());
    assert_eq!(tok.vocab_size(), slm.meta.output_dim);
    // Separators in text are scored as the EOS token, not as literal bytes.
    let doc = slm.encode_text("the cat sat.<|endoftext|>").unwrap();
    assert_eq!(doc.last(), tok.eos_id().as_ref());
    assert_eq!(doc.len(), tok.encode("the cat sat.").len() + 1);
}
