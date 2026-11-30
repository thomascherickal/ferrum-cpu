use super::*;

#[test]
fn the_run_keys_roundtrip_and_a_fresh_run_never_notes() {
    let r = run();
    let mut t = trainer(&r);
    let mut rng = Rng::new(5);
    drive(&mut t, &r, 1, 1, &mut rng, 4);
    let bytes = t.save_checkpoint(&rng);
    let g = crate::gguf::Gguf::parse(bytes.clone()).unwrap();
    for k in [
        "corpus_id",
        "batch_size",
        "window_stride",
        "window_len",
        "lr_settings",
        "epoch_rng",
    ] {
        assert!(g.meta(&format!("ferrum.ckpt.{k}")).is_some(), "{k}");
    }
    let mut u = trainer(&r);
    let rng2 = u.load_checkpoint_into(&bytes).unwrap();
    assert_eq!(u.run.corpus_id, t.run.corpus_id);
    assert_eq!(u.run.settings, t.run.settings);
    assert_eq!(
        (u.run.window, u.run.epoch_start),
        (Some(6), t.run.epoch_start)
    );
    assert_eq!(u.save_checkpoint(&rng2), bytes);
    // Same run: no note. Not resumed: nothing is checked.
    let now = t.run.settings.unwrap();
    assert_eq!(u.resume_check(&now, 6, Some("sha256:aa")).unwrap(), None);
    assert_eq!(t.resume_check(&now, 99, Some("sha256:bb")).unwrap(), None);
    // A malformed key is an error, not a silent skip.
    let bad = crate::ckpt::rewrite(
        &bytes,
        |m| {
            m.insert("ferrum.ckpt.window_len".into(), crate::MetaValue::U64(6));
        },
        None,
    );
    let e = u.load_checkpoint_into(&bad).err().unwrap().to_string();
    assert!(e.contains("window_len"), "{e}");
    let mut model = tiny(6, 8, 2, 2, 16, 1);
    let e = crate::llm_train::apply_checkpoint_weights(&mut model, bad).unwrap_err();
    assert!(e.to_string().contains("window_len"), "{e}");
}

#[test]
fn a_resume_refuses_another_corpus_batch_or_window() {
    let n = corpus().len();
    let e = resumed()
        .begin_run(
            &FinetuneRun {
                corpus_id: Some("sha256:bb".into()),
                ..run()
            },
            n,
        )
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("corpus sha256:aa") && e.contains("corpus is sha256:bb"),
        "{e}"
    );
    let e = resumed()
        .begin_run(&FinetuneRun { batch: 2, ..run() }, n)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("--batch is 2 but the checkpoint was trained with batch 4"),
        "{e}"
    );
    let e = resumed()
        .begin_run(&FinetuneRun { seq: 8, ..run() }, n)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("--seq is 8 but the checkpoint was trained with seq 6"),
        "{e}"
    );
    // A run without an id is not checked and keeps the checkpoint's.
    let mut t = resumed();
    t.begin_run(
        &FinetuneRun {
            corpus_id: None,
            ..run()
        },
        n,
    )
    .unwrap();
    assert_eq!(t.run.corpus_id.as_deref(), Some("sha256:aa"));
}
