use super::*;

#[test]
fn checkpoint_roundtrips_corpus_id() {
    let (mut net, rng) = trained_net(false, false);
    assert_eq!(net.corpus_id, None);
    let plain = net.save_checkpoint(&rng);
    net.corpus_id = Some("sha256:00ff".into());
    let bytes = net.save_checkpoint(&rng);
    assert!(bytes != plain);
    let (back, _) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert_eq!(back.corpus_id.as_deref(), Some("sha256:00ff"));
    assert_eq!(back.save_checkpoint(&rng), bytes);
    // A wrong type is an error, not a silent "no corpus".
    let b = crate::ckpt::rewrite(
        &bytes,
        |m| {
            m.insert("ferrum.ckpt.corpus_id".into(), MetaValue::U64(1));
        },
        None,
    );
    let err = TransformerNet::load_checkpoint(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("corpus_id"), "{err}");
}

#[test]
fn old_checkpoint_without_epoch_rng_still_loads() {
    let (net, rng) = TransformerNet::load_checkpoint(PRE_EPOCH_RNG).unwrap();
    assert_eq!(net.epoch_start, None);
    assert_eq!(net.corpus_id, None);
    assert_eq!(net.step_count(), 3);
    assert_eq!(rng.state(), 3354630805809648812);
    // Without an epoch start the writer emits exactly the old layout.
    assert_eq!(net.save_checkpoint(&rng), PRE_EPOCH_RNG);
    let info = TransformerNet::checkpoint_info(PRE_EPOCH_RNG.to_vec()).unwrap();
    assert_eq!((info.vocab, info.context, info.step), (3, 2, 3));
}

#[test]
fn checkpoint_info_reports_architecture_and_step() {
    let mut r = Rng::new(1);
    let mut net = TransformerNet::new(30, 8, 16, 2, 48, 3, &mut r).unwrap();
    let tokens: Vec<usize> = (0..100).map(|i| i % 30).collect();
    let mut rng = Rng::new(5);
    train_transformer_epoch(&mut net, &tokens, 8, &Adam::new(0.01), &mut rng).unwrap();
    let bytes = net.save_checkpoint(&rng);
    let info = TransformerNet::checkpoint_info(bytes).unwrap();
    assert_eq!(
        (
            info.vocab,
            info.context,
            info.embed,
            info.heads,
            info.hidden,
            info.blocks
        ),
        (30, 8, 16, 2, 48, 3)
    );
    assert_eq!(info.step, net.step_count());
    assert!(TransformerNet::checkpoint_info(b"junk".to_vec()).is_err());
}

#[test]
fn checkpoint_roundtrip_preserves_flags_and_rng() {
    let mut r = Rng::new(1);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut r).unwrap();
    net.set_qat(true);
    net.set_weight_tying(true);
    let tokens: Vec<usize> = (0..100).map(|i| i % 6).collect();
    let adam = Adam::new(0.01);
    let mut rng = Rng::new(5);
    train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();

    let bytes = net.save_checkpoint(&rng);
    let (mut net2, rng2) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert_eq!(net.snapshot_weights(), net2.snapshot_weights());
    assert_eq!(net.step_count(), net2.step_count());
    assert!(net2.qat_enabled());
    assert!(net2.weight_tying());
    assert_eq!(rng.state(), rng2.state(), "RNG state must round-trip");
}

#[test]
fn load_checkpoint_rejects_corrupt_data() {
    assert!(TransformerNet::load_checkpoint(b"").is_err());
    assert!(TransformerNet::load_checkpoint(b"XXXXjunkdata").is_err());
    let mut r = Rng::new(1);
    let net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut r).unwrap();
    let bytes = net.save_checkpoint(&r);
    // Truncated payload is rejected, not silently zero-filled.
    assert!(TransformerNet::load_checkpoint(&bytes[..bytes.len() / 2]).is_err());
}
