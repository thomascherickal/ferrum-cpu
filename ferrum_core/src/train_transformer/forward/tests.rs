use crate::rng::Rng;
use crate::train_transformer::test_support::tiny_net;
use crate::train_transformer::TransformerNet;

#[test]
fn forward_rejects_bad_token_counts() {
    let mut rng = Rng::new(1);
    let net = tiny_net(&mut rng);
    assert!(net.forward(&[]).is_err());
    assert!(net.forward(&[1, 2]).is_err()); // not a multiple of T=3
    assert!(net.forward(&[1, 2, 99]).is_err()); // token out of vocab
}

#[test]
fn dropout_forward_is_deterministic_per_seed_and_off_matches_plain() {
    let mut rng = Rng::new(1);
    let net = TransformerNet::new(6, 4, 8, 2, 32, 1, &mut rng).unwrap();
    let tokens = [1usize, 2, 3, 4];
    let (a, _) = net.forward_train(&tokens, 0.5, 123).unwrap();
    let (b, _) = net.forward_train(&tokens, 0.5, 123).unwrap();
    assert_eq!(a.data, b.data, "same seed must reproduce the dropout mask");
    let (c, _) = net.forward_train(&tokens, 0.5, 999).unwrap();
    assert_ne!(
        a.data, c.data,
        "a different seed must change the dropout pattern"
    );
    // dropout = 0 is exactly the plain forward.
    let (d, _) = net.forward_train(&tokens, 0.0, 123).unwrap();
    let (e, _) = net.forward(&tokens).unwrap();
    assert_eq!(d.data, e.data);
}
