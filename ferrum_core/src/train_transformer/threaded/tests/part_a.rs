use super::*;

/// The sharded path stops on a diverged loss too.
#[test]
fn threaded_early_stop_breaks_step_loop() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.01);
    let mut rng = Rng::new(99);
    let mut steps = 0;
    let mut on_step = |_: &TransformerNet, _: &Rng| -> crate::error::Result<bool> {
        steps += 1;
        Ok(false)
    };
    let mut src = tokens.as_slice();
    let res = super::super::epoch_sharded(
        &mut net,
        &mut src,
        8,
        &adam,
        &mut rng,
        2,
        usize::MAX,
        None,
        &mut on_step,
    );
    assert!(res.is_ok());
    assert_eq!(steps, 1);
}

#[test]
fn threaded_diverging_training_returns_an_error() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(1e30);
    let mut rng = Rng::new(99);
    let e = (0..5)
        .map(|_| train_transformer_epoch_threaded(&mut net, &tokens, 8, &adam, &mut rng, 2))
        .find(Result::is_err)
        .expect("lr 1e30 must diverge")
        .unwrap_err();
    assert!(matches!(e, crate::error::InferError::Diverged(_)), "{e:?}");
}

/// A token outside the vocabulary fails the shard that sees it, and the epoch reports it.
#[test]
fn threaded_out_of_range_token_is_an_error() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200)
        .map(|i| (i * 7) % 6 + (i == 100) as usize * 50)
        .collect();
    let r = train_transformer_epoch_threaded(
        &mut net,
        &tokens,
        8,
        &Adam::new(0.01),
        &mut Rng::new(1),
        2,
    );
    assert!(r.is_err());
}

/// `threads <= 1` must be the serial path, bit-for-bit.
#[test]
fn threaded_one_shard_matches_serial_bitwise() {
    let mut rng0 = Rng::new(7);
    let base = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.01);

    let mut serial = base.clone();
    let mut rs = Rng::new(99);
    let ls = train_transformer_epoch(&mut serial, &tokens, 8, &adam, &mut rs).unwrap();

    let mut threaded = base.clone();
    let mut rt = Rng::new(99);
    let lt =
        train_transformer_epoch_threaded(&mut threaded, &tokens, 8, &adam, &mut rt, 1).unwrap();

    assert_eq!(ls, lt, "loss differs with a single shard");
    assert_eq!(
        serial.snapshot_weights(),
        threaded.snapshot_weights(),
        "weights differ with a single shard"
    );
}
