use super::*;

/// Resuming from a mid-training checkpoint reproduces uninterrupted training
/// bit-for-bit — proving weights, Adam moments, step counter, and RNG state
/// are all preserved.
#[test]
fn checkpoint_resume_matches_uninterrupted_training() {
    let base = {
        let mut r = Rng::new(7);
        let mut n = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut r).unwrap();
        n.set_qat(true); // exercise the QAT path through the checkpoint
        n
    };
    let tokens: Vec<usize> = (0..300).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.02);

    // Uninterrupted: 6 epochs straight through.
    let mut net_a = base.clone();
    let mut rng_a = Rng::new(123);
    for _ in 0..6 {
        train_transformer_epoch(&mut net_a, &tokens, 16, &adam, &mut rng_a).unwrap();
    }

    // Interrupted: 3 epochs, checkpoint, reload, 3 more.
    let mut net_b = base.clone();
    let mut rng_b = Rng::new(123);
    for _ in 0..3 {
        train_transformer_epoch(&mut net_b, &tokens, 16, &adam, &mut rng_b).unwrap();
    }
    let bytes = net_b.save_checkpoint(&rng_b);
    drop(net_b);
    let (mut net_c, mut rng_c) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert!(net_c.qat_enabled(), "QAT flag must survive the checkpoint");
    for _ in 0..3 {
        train_transformer_epoch(&mut net_c, &tokens, 16, &adam, &mut rng_c).unwrap();
    }

    assert_eq!(net_a.step_count(), net_c.step_count());
    assert_eq!(
        net_a.snapshot_weights(),
        net_c.snapshot_weights(),
        "resumed training diverged from the uninterrupted run"
    );
}

#[test]
fn checkpoint_roundtrips_epoch_rng() {
    let (mut net, rng) = trained_net(false, false);
    // A net outside the config-driven loop writes no key and reads none back.
    let (plain, _) = TransformerNet::load_checkpoint(&net.save_checkpoint(&rng)).unwrap();
    assert_eq!(plain.epoch_start, None);
    let start = EpochStart {
        rng: u64::MAX - 1,
        step: net.step_count(),
        epoch: 3,
    };
    net.epoch_start = Some(start);
    let bytes = net.save_checkpoint(&rng);
    let (back, _) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert_eq!(back.epoch_start, Some(start));
    assert_eq!(back.save_checkpoint(&rng), bytes);
    // Malformed: a wrong type, a wrong length, a start after the checkpoint, epoch 0.
    let bad = |v: MetaValue| {
        let b = crate::ckpt::rewrite(
            &bytes,
            |m| {
                m.insert("ferrum.ckpt.epoch_rng".into(), v);
            },
            None,
        );
        TransformerNet::load_checkpoint(&b)
            .err()
            .unwrap()
            .to_string()
    };
    let step = net.step_count();
    let u64s = |v: Vec<u64>| NumArray::U64(v).into_meta();
    assert!(bad(MetaValue::U64(1)).contains("epoch_rng"));
    assert!(bad(u64s(vec![1, 2])).contains("[rng, step, epoch]"));
    assert!(bad(u64s(vec![1, step + 1, 1])).contains("[rng, step, epoch]"));
    assert!(bad(u64s(vec![1, step, 0])).contains("[rng, step, epoch]"));
}
