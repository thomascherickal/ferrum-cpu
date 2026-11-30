use super::*;

/// Data-parallel training reduces loss like the serial path.
#[test]
fn threaded_multishard_reduces_loss() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..400).map(|i| i % 4).collect();
    let adam = Adam::new(0.01);
    let mut rng = Rng::new(123);
    let first =
        train_transformer_epoch_threaded(&mut net, &tokens, 16, &adam, &mut rng, 4).unwrap();
    let mut last = first;
    for _ in 0..30 {
        last = train_transformer_epoch_threaded(&mut net, &tokens, 16, &adam, &mut rng, 4).unwrap();
    }
    assert!(
        last < first * 0.5,
        "threaded loss did not halve: {first:.4} → {last:.4}"
    );
}

/// Tied training is still bit-identical across the serial and single-shard
/// threaded paths (the sync/fold hooks run in both).
#[test]
fn tied_threaded_one_shard_matches_serial() {
    let mut rng0 = Rng::new(7);
    let mut base = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    base.set_weight_tying(true);
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.01);
    let mut serial = base.clone();
    let mut rs = Rng::new(9);
    let mut threaded = base.clone();
    let mut rt = Rng::new(9);
    for _ in 0..3 {
        train_transformer_epoch(&mut serial, &tokens, 8, &adam, &mut rs).unwrap();
        train_transformer_epoch_threaded(&mut threaded, &tokens, 8, &adam, &mut rt, 1).unwrap();
    }
    assert_eq!(serial.snapshot_weights(), threaded.snapshot_weights());
}

/// The shared-weight (no-clone) data-parallel path stays numerically in
/// step with the serial path across several epochs — the memory fix changes
/// only allocation, not the math.
#[test]
fn threaded_shared_weights_track_serial_over_epochs() {
    let mut rng0 = Rng::new(7);
    let base = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.02);
    let batch = tokens.len() - 4; // one optimizer step per epoch (all windows)

    let mut serial = base.clone();
    let mut rs = Rng::new(3);
    let mut par = base.clone();
    let mut rp = Rng::new(3);
    for _ in 0..5 {
        train_transformer_epoch(&mut serial, &tokens, batch, &adam, &mut rs).unwrap();
        train_transformer_epoch_threaded(&mut par, &tokens, batch, &adam, &mut rp, 4).unwrap();
    }
    let sw = serial.snapshot_weights();
    let pw = par.snapshot_weights();
    for (a, b) in sw.iter().zip(&pw) {
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() < 1e-3,
                "shared-weight path drifted from serial: {x} vs {y}"
            );
        }
    }
}

/// For a fixed `threads` value, training is reproducible regardless of how
/// the OS schedules the worker threads (deterministic shard reduction).
#[test]
fn threaded_training_is_reproducible() {
    let mut rng0 = Rng::new(5);
    let base = TransformerNet::new(5, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..300).map(|i| (i * 11) % 5).collect();
    let adam = Adam::new(0.01);
    let run = || {
        let mut n = base.clone();
        let mut r = Rng::new(321);
        for _ in 0..10 {
            train_transformer_epoch_threaded(&mut n, &tokens, 12, &adam, &mut r, 4).unwrap();
        }
        n.snapshot_weights()
    };
    assert_eq!(run(), run(), "threaded training is not reproducible");
}
