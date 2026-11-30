use super::*;

#[test]
fn check_loss_finite_rejects_nan_and_infinity() {
    assert!(super::super::check_loss_finite(1.5, 1).is_ok());
    for bad in [f32::NAN, f32::INFINITY] {
        let e = super::super::check_loss_finite(bad, 7).unwrap_err();
        assert!(matches!(e, crate::error::InferError::Diverged(_)), "{e:?}");
        assert!(e.to_string().contains("step 7"), "{e}");
    }
}

/// An absurd learning rate blows the weights up; training must stop with an
/// error instead of carrying on with NaN weights.
#[test]
fn diverging_training_returns_an_error() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(1e30);
    let mut rng = Rng::new(99);
    let e = (0..5)
        .map(|_| train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng))
        .find(Result::is_err)
        .expect("lr 1e30 must diverge")
        .unwrap_err();
    assert!(matches!(e, crate::error::InferError::Diverged(_)), "{e:?}");
}

#[test]
fn training_reduces_loss() {
    let mut rng = Rng::new(7);
    // vocab=4, T=4, C=8, heads=2, hidden=16, 1 block
    let mut net = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng).unwrap();
    // A perfectly periodic token stream — trivially learnable.
    let tokens: Vec<usize> = (0..200).map(|i| i % 4).collect();
    let adam = Adam::new(0.01);
    let first = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    let mut last = first;
    for _ in 0..30 {
        last = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    }
    assert!(
        last < first * 0.5,
        "loss did not halve: {first:.4} → {last:.4}"
    );
}

#[test]
fn training_with_dropout_reduces_loss() {
    let mut rng = Rng::new(7);
    let mut net = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng).unwrap();
    net.set_dropout(0.2);
    assert!((net.dropout() - 0.2).abs() < 1e-6);
    let tokens: Vec<usize> = (0..200).map(|i| i % 4).collect();
    let adam = Adam::new(0.01);
    let first = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    let mut last = first;
    for _ in 0..40 {
        last = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    }
    assert!(
        last < first * 0.7,
        "dropout training did not reduce loss: {first:.4} → {last:.4}"
    );
}

/// A true epoch covers every window exactly once: with `batch_size = 1` it
/// takes exactly `num_windows` optimizer steps, and with a batch larger than
/// the corpus exactly one step — never sampling with replacement.
#[test]
fn epoch_makes_one_pass_over_all_windows() {
    let mut rng0 = Rng::new(7);
    let mut net = TransformerNet::new(5, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..50).map(|i| i % 5).collect();
    let num_windows = (tokens.len() - 4) as u64;
    let adam = Adam::new(0.01);
    let mut rng = Rng::new(1);

    let before = net.step_count();
    train_transformer_epoch(&mut net, &tokens, 1, &adam, &mut rng).unwrap();
    assert_eq!(
        net.step_count() - before,
        num_windows,
        "batch_size=1 must take exactly num_windows steps"
    );

    let before = net.step_count();
    train_transformer_epoch(&mut net, &tokens, 10_000, &adam, &mut rng).unwrap();
    assert_eq!(
        net.step_count() - before,
        1,
        "an over-sized batch must take exactly one full-corpus step"
    );
}
