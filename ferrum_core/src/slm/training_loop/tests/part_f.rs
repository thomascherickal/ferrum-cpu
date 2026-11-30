use super::*;

#[test]
fn metrics_csv_has_a_finite_row_per_step_and_leaves_the_weights_alone() {
    let corpus = RESUME_CORPUS.repeat(40);
    let csv = scratch_ckpt("metrics").replace(".fckp", ".csv");
    let _ = std::fs::remove_file(&csv);
    let (ck_plain, ck_csv) = (scratch_ckpt("metrics_a"), scratch_ckpt("metrics_b"));
    let plain = TransformerConfig {
        cosine_lr: true,
        warmup_steps: 2,
        ..resume_cfg(&ck_plain)
    };
    let with_csv = TransformerConfig {
        metrics_csv: csv.clone(),
        ..TransformerConfig {
            checkpoint_path: ck_csv.clone(),
            ..plain.clone()
        }
    };
    let steps = *epoch_ends(&corpus, &plain).last().unwrap();
    epoch_ends(&corpus, &with_csv);
    assert_eq!(
        std::fs::read(&ck_plain).unwrap(),
        std::fs::read(&ck_csv).unwrap(),
        "the CSV must not change training"
    );
    let text = std::fs::read_to_string(&csv).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("step,epoch,loss,lr,grad_norm,tokens_per_sec,elapsed")
    );
    let rows: Vec<Vec<f64>> = lines
        .map(|l| l.split(',').map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!(rows.len() as u64, steps);
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r.len(), 7);
        assert!(r.iter().all(|x| x.is_finite()), "{r:?}");
        assert_eq!(r[0], (i + 1) as f64);
        assert!(r[2] > 0.0 && r[4] > 0.0 && r[5] > 0.0, "{r:?}");
    }
    assert_eq!(rows.last().unwrap()[1], 3.0, "three epochs");
    assert!(rows[0][3] < rows[2][3], "warmup raises the lr: {rows:?}");
}

#[test]
fn progress_line_reports_step_rate_and_elapsed() {
    let line = progress_line(30, 120, 30, 3000.0, 60.0, Some(0.5));
    assert_eq!(
        line,
        "[train] step 30/120  tokens/s 50  grad_norm 0.500  elapsed 60s  eta 3m00s"
    );
    // Without a norm the field is absent; a zero elapsed time never divides by zero.
    let line = progress_line(1, 2, 1, 8.0, 0.0, None);
    assert!(
        line.contains("tokens/s") && !line.contains("grad_norm"),
        "{line}"
    );
}

#[test]
fn log_every_steps_defaults_off_and_training_runs_with_it_on() {
    assert_eq!(TransformerConfig::default().log_every_steps, 0);
    let cfg = TransformerConfig {
        log_every_steps: 2,
        epochs: 1,
        checkpoint_every: 0,
        ..resume_cfg("")
    };
    let corpus = RESUME_CORPUS.repeat(40);
    // Epoch mode and budget mode both print progress and still train.
    assert_eq!(epoch_ends(&corpus, &cfg).len(), 1);
    let budget = TransformerConfig {
        max_tokens: 6 * 4 * 8,
        ..cfg
    };
    assert_eq!(epoch_ends(&corpus, &budget), vec![6]);
}

#[test]
fn write_checkpoint_fails_on_unwritable_path() {
    let mut rng = Rng::new(1);
    let net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng).unwrap();
    let res = super::super::write_checkpoint("/dev/null/impossible/ckpt.ferrum", &net, &rng);
    assert!(res.is_err());
}
