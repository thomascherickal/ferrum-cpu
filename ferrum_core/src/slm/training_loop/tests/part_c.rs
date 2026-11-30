use super::*;

#[test]
fn resume_mid_epoch_finishes_the_partial_epoch() {
    let ckpt = scratch_ckpt("resume");
    let corpus = RESUME_CORPUS.repeat(40);
    let base = resume_cfg(&ckpt);
    // Uninterrupted run: record the step count at the end of every epoch.
    let full = epoch_ends(&corpus, &base);
    assert_eq!(full.len(), 3);
    let spe = full[0];
    assert!(spe > 5 && full == vec![spe, 2 * spe, 3 * spe], "{full:?}");
    // Interrupted run: train only 5 steps, then resume to 3 epochs.
    let _ = std::fs::remove_file(&ckpt);
    let short = TransformerConfig {
        max_tokens: 5 * 4 * 8,
        ..base.clone()
    };
    assert_eq!(epoch_ends(&corpus, &short), vec![5]);
    let resumed = TransformerConfig {
        resume: true,
        ..base.clone()
    };
    // The partial epoch is finished first: epoch boundaries line up.
    assert_eq!(epoch_ends(&corpus, &resumed), full);

    // Through the public API the epochs are numbered 1..=3 as well.
    let _ = std::fs::remove_file(&ckpt);
    GenerativeSLM::train_transformer_config(
        &corpus,
        &TransformerConfig {
            max_tokens: 5 * 4 * 8,
            ..base.clone()
        },
        &mut Rng::new(1),
        crate::slm::test_support::ignore_progress,
    )
    .unwrap();
    let mut epochs_seen = Vec::new();
    GenerativeSLM::train_transformer_config(&corpus, &resumed, &mut Rng::new(1), |ep, _| {
        epochs_seen.push(ep)
    })
    .unwrap();
    assert_eq!(epochs_seen, vec![1, 2, 3]);
    let (net, _) = TransformerNet::load_checkpoint(&std::fs::read(&ckpt).unwrap()).unwrap();
    assert_eq!(
        net.step_count(),
        3 * spe,
        "resumed run must end on the same step"
    );
}

#[test]
fn resume_mid_epoch_with_a_token_budget_keeps_epoch_boundaries() {
    let ckpt = scratch_ckpt("resume_budget");
    let corpus = RESUME_CORPUS.repeat(40);
    let base = resume_cfg(&ckpt);
    let spe = epoch_ends(&corpus, &base)[0];
    let _ = std::fs::remove_file(&ckpt);
    let short = TransformerConfig {
        max_tokens: 5 * 4 * 8,
        ..base.clone()
    };
    epoch_ends(&corpus, &short);
    // Budget of 2 epochs + 3 steps, resumed 5 steps in: finishes epoch 1,
    // runs epoch 2, then stops 3 steps into epoch 3.
    let resumed = TransformerConfig {
        resume: true,
        max_tokens: (2 * spe + 3) * 4 * 8,
        ..base
    };
    assert_eq!(
        epoch_ends(&corpus, &resumed),
        vec![spe, 2 * spe, 2 * spe + 3]
    );
}

#[test]
fn resume_mid_epoch_replays_the_interrupted_epoch_exactly() {
    for threads in [1, 2] {
        let full_ck = scratch_ckpt(&format!("exact_full{threads}"));
        let full = epoch_ends_threaded(&RESUME_CORPUS.repeat(5), &drift_cfg(&full_ck), threads);
        assert_eq!(full, vec![5, 10, 16, 21], "the epochs must drift");
        let full_bytes = std::fs::read(&full_ck).unwrap();
        // 21 / 2 + 3 = 13: three steps into the third epoch (13 % 6 would say one), and
        // 10: the last step of the second epoch (10 % 6 would say four into it).
        for stop in [13, 10] {
            let tag = format!("exact_{threads}_{stop}");
            let (ends, bytes) = interrupted_run(&tag, stop, threads, |b| b);
            let rest: Vec<u64> = full.iter().copied().filter(|&e| e > stop).collect();
            assert_eq!(ends, rest, "threads {threads}, stop {stop}");
            assert!(
                bytes == full_bytes,
                "threads {threads}, stop {stop}: checkpoints differ"
            );
        }
    }
}
