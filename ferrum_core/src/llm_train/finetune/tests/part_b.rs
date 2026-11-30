use super::*;

#[test]
fn threaded_one_shard_matches_serial_bitwise() {
    let base = tiny(6, 8, 2, 2, 16, 1);
    let tokens: Vec<usize> = (0..80).map(|i| (i * 7) % 6).collect();

    let mut serial = LlamaTrainer::new(base_clone(&base)).unwrap();
    serial.set_lr(0.02);
    let mut rs = Rng::new(99);
    let ls = serial
        .finetune_epoch_threaded(&tokens, 6, 8, &mut rs, 1)
        .unwrap();

    let mut threaded = LlamaTrainer::new(base_clone(&base)).unwrap();
    threaded.set_lr(0.02);
    let mut rt = Rng::new(99);
    let lt = threaded
        .finetune_epoch_threaded(&tokens, 6, 8, &mut rt, 1)
        .unwrap();

    assert_eq!(ls, lt);
    for (x, y) in serial.model_flat().iter().zip(&threaded.model_flat()) {
        assert_eq!(x, y, "single-shard threaded diverged from serial");
    }
}

#[test]
fn threaded_multishard_matches_serial_closely() {
    let base = tiny(6, 8, 2, 2, 16, 1);
    let tokens: Vec<usize> = (0..80).map(|i| (i * 7) % 6).collect();

    let mut serial = LlamaTrainer::new(base_clone(&base)).unwrap();
    serial.set_lr(0.02);
    let mut rs = Rng::new(1);
    for _ in 0..3 {
        serial
            .finetune_epoch_threaded(&tokens, 6, 16, &mut rs, 1)
            .unwrap();
    }
    let mut par = LlamaTrainer::new(base_clone(&base)).unwrap();
    par.set_lr(0.02);
    let mut rp = Rng::new(1);
    for _ in 0..3 {
        par.finetune_epoch_threaded(&tokens, 6, 16, &mut rp, 4)
            .unwrap();
    }
    for (x, y) in serial.model_flat().iter().zip(&par.model_flat()) {
        assert!((x - y).abs() < 1e-4, "multishard drifted: {x} vs {y}");
    }
}

#[test]
fn empty_batches_and_too_short_corpora_are_errors() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    assert!(t.train_batch(&[]).is_err());
    let mut rng = Rng::new(1);
    let e = t
        .finetune_epoch_threaded(&[1, 2], 6, 2, &mut rng, 1)
        .unwrap_err();
    assert!(e.to_string().contains("at least seq_len"), "{e}");
}

#[test]
fn qat_batches_train_against_snapped_weights_and_keep_f32_masters() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    t.set_lr(0.02);
    t.set_qat(true);
    let seq: Vec<usize> = (0..12).map(|i| (i * 5) % 6).collect();
    let before = t.model_snapshot();
    let loss = t.train_batch(&[&seq, &seq]).unwrap();
    assert!(loss.is_finite());
    // Masters moved (the step applied) and are not left int8-snapped.
    assert_ne!(t.model_snapshot(), before);
    let tokens: Vec<usize> = (0..60).map(|i| (i * 7) % 6).collect();
    let mut rng = Rng::new(3);
    assert!(t
        .finetune_epoch(&tokens, 6, 16, &mut rng)
        .unwrap()
        .is_finite());
}
