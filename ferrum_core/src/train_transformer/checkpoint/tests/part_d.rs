use super::*;

#[test]
fn checkpoint_is_gguf_and_roundtrips() {
    let mut rng = Rng::new(5);
    let net = TransformerNet::new(30, 8, 16, 2, 32, 1, &mut rng).unwrap();
    let bytes = net.save_checkpoint(&rng);
    assert_eq!(&bytes[..4], b"GGUF");
    let g = crate::gguf::Gguf::parse(bytes.clone()).unwrap();
    assert_eq!(g.architecture(), Some("ferrum-checkpoint"));
    let (net2, rng2) = TransformerNet::load_checkpoint(&bytes).unwrap();
    assert_eq!(net2.save_checkpoint(&rng2), bytes);
    // The owning variant parses in place and yields the same net; errors are the same.
    let (net3, rng3) = TransformerNet::load_checkpoint_from_vec(bytes.clone()).unwrap();
    assert_eq!(net3.save_checkpoint(&rng3), bytes);
    let e = TransformerNet::load_checkpoint_from_vec(b"FCKP\x01\x00\x00\x00".to_vec())
        .err()
        .unwrap();
    assert!(e.to_string().contains("pre-GGUF checkpoint (FCKP)"), "{e}");
}

#[test]
fn checkpoint_roundtrips_every_field_bit_exactly() {
    for (tie, qat) in [(false, false), (true, false), (false, true), (true, true)] {
        let (net, rng) = trained_net(tie, qat);
        assert!(net.step_count() > 0);
        let (net2, rng2) = TransformerNet::load_checkpoint(&net.save_checkpoint(&rng)).unwrap();
        assert_eq!(net2.qat_enabled(), qat);
        assert_eq!(net2.weight_tying(), tie);
        assert_eq!(net2.step_count(), net.step_count());
        assert_eq!(rng2.state(), rng.state());
        assert_eq!(net2.hidden_dim(), net.hidden_dim());
        let (a, b) = (net.params_all(), net2.params_all());
        assert_eq!(a.len(), b.len());
        let mut moments = 0.0f32;
        for (p, q) in a.iter().zip(&b) {
            for (x, y) in [(&p.data, &q.data), (&p.m, &q.m), (&p.v, &q.v)] {
                assert_eq!(x.shape, y.shape);
                assert!(x
                    .data
                    .iter()
                    .zip(&y.data)
                    .all(|(u, w)| u.to_bits() == w.to_bits()));
            }
            moments += p.m.data.iter().map(|v| v.abs()).sum::<f32>();
        }
        assert!(moments > 0.0, "test must exercise non-zero Adam moments");
    }
}

#[test]
fn old_checkpoint_magic_is_a_clear_error() {
    let err = TransformerNet::load_checkpoint(b"FCKP\x01\x00\x00\x00")
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("pre-GGUF checkpoint (FCKP)"), "{err}");
    assert!(err.contains("retrain or start a new checkpoint"), "{err}");
}

#[test]
fn checkpoint_rejects_foreign_truncated_and_wrong_architecture() {
    for junk in [&b""[..], b"XXXXjunkdata", b"GGUF"] {
        assert!(TransformerNet::load_checkpoint(junk).is_err());
    }
    let (net, rng) = trained_net(false, false);
    let bytes = net.save_checkpoint(&rng);
    for cut in [bytes.len() / 2, bytes.len() - 1, 100] {
        assert!(
            TransformerNet::load_checkpoint(&bytes[..cut]).is_err(),
            "cut {cut}"
        );
    }
    let other = crate::ckpt::rewrite(
        &bytes,
        |m| {
            m.insert(
                "general.architecture".into(),
                crate::gguf::MetaValue::String("gpt2".into()),
            );
        },
        None,
    );
    let err = TransformerNet::load_checkpoint(&other)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("not a ferrum-checkpoint"), "{err}");
}
