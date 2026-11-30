use super::*;

#[test]
fn validated_training_refuses_zero_epochs() {
    let corpus: String = "abcd".repeat(80);
    let vcfg = ValidationConfig {
        val_fraction: 0.2,
        patience: 0,
    };
    let mut rng = Rng::new(7);
    let res = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &t5_cfg(0),
        1,
        &vcfg,
        &mut rng,
        crate::slm::test_support::ignore_validation,
    );
    assert!(
        matches!(res, Err(InferError::DimMismatch(msg)) if msg.contains("training ran zero epochs"))
    );
}

#[test]
fn validated_training_threads_zero_auto() {
    let corpus: String = "abcd".repeat(80);
    let vcfg = ValidationConfig {
        val_fraction: 0.2,
        patience: 0,
    };
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &t5_cfg(1),
        0,
        &vcfg,
        &mut rng,
        crate::slm::test_support::ignore_validation,
    );
    assert!(slm.is_ok());
}

/// The returned model is the best-by-validation checkpoint, not the last
/// epoch's. Re-scoring the returned model on the reconstructed validation
/// split must reproduce the lowest cross-entropy seen during training.
#[test]
fn validated_training_returns_best_checkpoint() {
    let corpus: String = "abcd".repeat(80); // 320 chars, periodic
    let frac = 0.2f32;
    let vcfg = ValidationConfig {
        val_fraction: frac,
        patience: 0,
    };
    let mut evals: Vec<(usize, f32, bool)> = Vec::new();
    let mut rng = Rng::new(7);
    let slm = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &t5_cfg(12),
        1,
        &vcfg,
        &mut rng,
        |p| evals.push((p.epoch, p.val.cross_entropy, p.is_best)),
    )
    .unwrap();

    assert_eq!(evals.len(), 12, "patience=0 runs every epoch");
    assert!(
        evals.iter().any(|&(_, _, best)| best),
        "no epoch was ever best"
    );
    let min_ce = evals
        .iter()
        .map(|&(_, ce, _)| ce)
        .fold(f32::INFINITY, f32::min);

    // Reconstruct the validation split exactly as the trainer does.
    let chars: Vec<char> = corpus.chars().collect();
    let total = chars.len();
    let val_chars = ((total as f32) * frac).round() as usize;
    let val_chars = val_chars.clamp(1, total - 1);
    let val_text: String = chars[total - val_chars..].iter().collect();

    let returned_ce = slm.evaluate(&val_text).unwrap().cross_entropy;
    assert!(
        (returned_ce - min_ce).abs() < 1e-4,
        "returned model CE {returned_ce} is not the best {min_ce}"
    );
}
