use super::*;

#[test]
fn a_checkpoint_without_epoch_rng_resumes_with_a_reshuffle() {
    let full_ck = scratch_ckpt("reshuffle_full");
    let full = epoch_ends_threaded(&RESUME_CORPUS.repeat(5), &drift_cfg(&full_ck), 1);
    let strip = |b: Vec<u8>| {
        crate::ckpt::rewrite(
            &b,
            |m| {
                assert!(m.remove("ferrum.ckpt.epoch_rng").is_some());
            },
            None,
        )
    };
    // As before the key existed: 13 % 6 = 1 step counts as done, the epoch is reshuffled.
    let (ends, bytes) = interrupted_run("reshuffle", 13, 1, strip);
    assert_eq!(ends.len(), 2, "{ends:?}");
    assert!(
        bytes != std::fs::read(&full_ck).unwrap(),
        "{full:?} vs {ends:?}"
    );
    // The resumed run itself writes the key again.
    let (net, _) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert_eq!(net.epoch_start.map(|e| e.epoch), Some(4));
    let note = super::super::reshuffle_note(13);
    assert!(
        note.contains("step 13") && note.contains("ferrum.ckpt.epoch_rng"),
        "{note}"
    );
}

#[test]
fn validated_resume_starts_from_the_resumed_models_score() {
    let ckpt = scratch_ckpt("vresume");
    let corpus = RESUME_CORPUS.repeat(40);
    let cfg = TransformerConfig {
        epochs: 4,
        checkpoint_every: 0,
        ..resume_cfg(&ckpt)
    };
    let val = ValidationConfig {
        val_fraction: 0.2,
        patience: 0,
    };
    let mut first = Vec::new();
    GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &cfg,
        1,
        &val,
        &mut Rng::new(1),
        |p| first.push(p.is_best),
    )
    .unwrap();
    assert!(first[0], "a fresh run's first epoch is the best so far");
    // Resume with 4 more epochs at lr 0 (no change): no epoch may claim
    // "best", because none improves on the resumed model's own score.
    let resumed = TransformerConfig {
        resume: true,
        epochs: 8,
        lr: 0.0,
        ..cfg
    };
    let mut bests = Vec::new();
    let slm = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &resumed,
        1,
        &val,
        &mut Rng::new(1),
        |p| bests.push(p.is_best),
    )
    .unwrap();
    assert_eq!(bests.len(), 4);
    assert!(bests.iter().all(|b| !b), "{bests:?}");
    // The resumed model itself is what comes back.
    assert!(slm.generate("the cat", 5, 0.5, &mut Rng::new(1)).is_ok());
    // Resuming a run that already finished trains nothing and still returns it.
    let done = TransformerConfig {
        epochs: 8,
        ..resumed
    };
    let mut calls = 0;
    GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &done,
        1,
        &val,
        &mut Rng::new(1),
        |_| calls += 1,
    )
    .unwrap();
    assert_eq!(calls, 0);
}
