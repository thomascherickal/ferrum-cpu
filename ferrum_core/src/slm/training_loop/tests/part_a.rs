use super::*;

#[test]
fn tokens_per_step_is_the_product_and_refuses_overflow() {
    assert_eq!(super::super::tokens_per_step(16, 256).unwrap(), 4096);
    let e = super::super::tokens_per_step(usize::MAX, 512)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("too large to train") && e.contains("--batch"),
        "{e}"
    );
    assert_eq!(
        super::super::tokens_per_step(1, usize::MAX).unwrap(),
        usize::MAX
    );
}

#[test]
fn a_failing_metrics_row_write_ends_the_run() {
    let cfg = TransformerConfig {
        metrics_csv: "unused.csv".into(),
        max_tokens: 4 * 8,
        ..resume_cfg("")
    };
    let tc = crate::slm::corpus::tokenize_for_lm_cfg(RESUME_CORPUS, &cfg).unwrap();
    let mut rng = Rng::new(1);
    let mut net = super::super::prepare_net(&cfg, tc.vocab_size, &mut rng).unwrap();
    let err = super::super::run_training_with(
        &mut net,
        &mut tc.tokens.as_slice(),
        &cfg,
        1,
        &mut rng,
        &mut |_, _, _| Ok(true),
        |_, _| Ok(super::super::CsvLog::to(Box::new(FullDisk))),
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "i/o error: disk full");
    assert_eq!(net.step_count(), 1, "the step ran, its row did not land");
    std::io::Write::flush(&mut FullDisk).unwrap(); // only writes fail
}

#[test]
fn resume_refuses_a_changed_batch_or_stride_and_accepts_the_same() {
    let ckpt = short_run("settings_refuse", None);
    let before = std::fs::read(&ckpt).unwrap();
    let was = resume_cfg(&ckpt);
    let err = resume_edited(&ckpt, |c| c.batch_size = was.batch_size + 1)
        .err()
        .unwrap()
        .to_string();
    let (a, b) = (was.batch_size, was.batch_size + 1);
    assert!(
        err.contains("--batch is ")
            && err.contains(&format!("batch {a}"))
            && err.contains(&b.to_string()),
        "{err}"
    );
    let err = resume_edited(&ckpt, |c| c.window_stride = 3)
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("--stride is 3") && err.contains("stride"),
        "{err}"
    );
    assert_eq!(
        std::fs::read(&ckpt).unwrap(),
        before,
        "a refusal writes nothing"
    );
    resume_edited(&ckpt, |_| {}).unwrap();
}

#[test]
fn resume_with_changed_learning_rate_settings_proceeds() {
    let ckpt = short_run("settings_note", None);
    resume_edited(&ckpt, |c| {
        c.lr *= 0.5;
        c.cosine_lr = true;
        c.warmup_steps = 2;
        c.grad_clip = 1.0;
    })
    .unwrap();
}
