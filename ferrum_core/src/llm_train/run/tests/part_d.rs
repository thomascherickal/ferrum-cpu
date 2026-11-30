use super::*;

#[test]
fn an_old_checkpoint_resumes_as_before_with_a_note() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    t.set_lr(0.02);
    let mut rng = t.load_checkpoint_into(PRE_RUN_KEYS).unwrap();
    assert_eq!(t.step_count(), 3);
    assert_eq!(
        t.save_checkpoint(&rng),
        PRE_RUN_KEYS,
        "no key appears on a re-save"
    );
    let r = FinetuneRun {
        dropout: 0.0,
        warmup: 0,
        weight_decay: 0.0,
        ..run()
    };
    let note = t
        .resume_check(
            &super::super::RunSettings {
                batch: 4,
                stride: 1,
                lr: 0.02,
                cosine: false,
                warmup: 0,
                clip: 1.0,
                weight_decay: 0.0,
                dropout: 0.0,
            },
            6,
            Some("sha256:aa"),
        )
        .unwrap();
    assert_eq!(note.as_deref(), Some(OLD_CHECKPOINT_NOTE));
    // As before: no replay, the next epoch is a fresh full one (9 more steps).
    let tokens: Vec<usize> = (0..40).map(|i| (i * 7) % 6).collect();
    assert_eq!(t.begin_run(&r, tokens.len()).unwrap(), 3);
    t.finetune_epoch_until(&tokens, 6, 4, &mut rng, 1, &mut |_| false)
        .unwrap();
    assert_eq!(t.step_count(), 12);
    assert_eq!(t.run.epoch_start.map(|e| (e.step, e.epoch)), Some((3, 1)));

    // Test resume_check with epoch_start Some(_) and settings None
    t.run.resumed = true;
    t.run.settings = None;
    let s = super::super::RunSettings {
        batch: 4,
        stride: 1,
        lr: 0.02,
        cosine: false,
        warmup: 0,
        clip: 1.0,
        weight_decay: 0.0,
        dropout: 0.0,
    };
    let note = t.resume_check(&s, 6, Some("sha256:aa")).unwrap();
    assert!(note
        .unwrap()
        .contains("no recorded corpus or training settings"));

    // Test window mismatch refusal and matching window
    t.run.settings = Some(s);
    t.run.window = Some(10);
    assert!(t.resume_check(&s, 6, Some("sha256:aa")).is_err());
    t.run.window = Some(6);
    assert!(t.resume_check(&s, 6, Some("sha256:aa")).is_ok());
}
