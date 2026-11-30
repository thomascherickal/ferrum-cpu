use super::*;

/// Multi-shard data-parallel must match the serial gradient/step to within
/// floating-point regrouping error after one step (batch = all windows).
#[test]
fn threaded_multishard_matches_serial_one_step() {
    let mut rng0 = Rng::new(7);
    let base = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.05);
    let batch = tokens.len() - 4; // a single optimizer step over every window

    let mut serial = base.clone();
    let mut rs = Rng::new(1);
    let ls = train_transformer_epoch(&mut serial, &tokens, batch, &adam, &mut rs).unwrap();

    let mut par = base.clone();
    let mut rp = Rng::new(1);
    let lp = train_transformer_epoch_threaded(&mut par, &tokens, batch, &adam, &mut rp, 4).unwrap();

    assert!(
        (ls - lp).abs() < 1e-4,
        "loss diverged: serial {ls} vs threaded {lp}"
    );
    let sw = serial.snapshot_weights();
    let pw = par.snapshot_weights();
    for (a, b) in sw.iter().zip(&pw) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "weight diverged: {x} vs {y}");
        }
    }
}

/// The QAT path must also behave identically for a single shard.
#[test]
fn threaded_qat_one_shard_matches_serial() {
    let mut rng0 = Rng::new(13);
    let mut base = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    base.set_qat(true);
    let tokens: Vec<usize> = (0..200).map(|i| (i * 3) % 6).collect();
    let adam = Adam::new(0.01);

    let mut serial = base.clone();
    let mut rs = Rng::new(5);
    for _ in 0..3 {
        train_transformer_epoch(&mut serial, &tokens, 8, &adam, &mut rs).unwrap();
    }
    let mut threaded = base.clone();
    let mut rt = Rng::new(5);
    for _ in 0..3 {
        train_transformer_epoch_threaded(&mut threaded, &tokens, 8, &adam, &mut rt, 1).unwrap();
    }
    assert_eq!(serial.snapshot_weights(), threaded.snapshot_weights());
}

/// QAT and gradient clipping must also run (and stay finite, restoring the
/// f32 masters) on the multi-shard path.
#[test]
fn threaded_multishard_qat_and_clip_train_and_keep_masters() {
    let mut rng0 = Rng::new(21);
    let mut net = TransformerNet::new(4, 32, 32, 2, 32, 1, &mut rng0).unwrap();
    net.set_qat(true);
    net.set_grad_clip(Some(0.05));
    let tokens: Vec<usize> = (0..200).map(|i| (i * 3) % 4).collect();
    let adam = Adam::new(0.01);
    let mut rng = Rng::new(9);
    let before = net.snapshot_weights();
    let first =
        train_transformer_epoch_threaded(&mut net, &tokens, 16, &adam, &mut rng, 3).unwrap();
    let mut last = first;
    for _ in 0..5 {
        last = train_transformer_epoch_threaded(&mut net, &tokens, 16, &adam, &mut rng, 3).unwrap();
    }
    assert!(first.is_finite() && last < first, "{first} -> {last}");
    let after = net.snapshot_weights();
    assert!(after.iter().flatten().all(|v| v.is_finite()));
    assert_ne!(before, after);
    // masters are restored after each step: they are not sitting on the Q8_0 grid
    let mut snapped = after.clone();
    net.fake_quantize_weights();
    let grid = net.snapshot_weights();
    assert_ne!(
        snapped.remove(0),
        grid[0],
        "f32 masters must not be left snapped"
    );
}
