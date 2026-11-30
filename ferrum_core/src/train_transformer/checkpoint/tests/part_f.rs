use super::*;

/// Crafted headers must fail fast with `Err`; if any of them drove an
/// allocation (4e9 x 4e9 elements, 4e9 blocks) the test process would abort.
#[test]
fn crafted_headers_are_rejected_before_any_allocation() {
    use crate::gguf::MetaValue;
    let mut r = Rng::new(1);
    let net = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut r).unwrap();
    let bytes = net.save_checkpoint(&r);
    let with = |k: &str, v: u32| {
        let k = format!("ferrum.ckpt.{k}");
        crate::ckpt::rewrite(
            &bytes,
            move |m| {
                m.insert(k, MetaValue::U32(v));
            },
            None,
        )
    };
    let cases: [(&str, u32); 14] = [
        ("vocab", 4_000_000_000),
        ("context", 4_000_000_000),
        ("embed", 4_000_000_000),
        ("hidden", 4_000_000_000),
        ("blocks", 4_000_000_000),
        ("heads", 4_000_000_000),
        ("embed", 0),
        ("context", 0),
        ("hidden", 0),
        ("blocks", 0),
        ("heads", 0),
        ("heads", 3),  // does not divide embed 8
        ("blocks", 1), // fewer blocks than the tensor directory holds
        ("blocks", 3), // more blocks than it holds
    ];
    for (k, v) in cases {
        let t = std::time::Instant::now();
        let e = TransformerNet::load_checkpoint(&with(k, v)).err();
        assert!(e.is_some(), "{k}={v} must be rejected");
        assert!(t.elapsed().as_secs() < 5, "{k}={v} took too long");
    }
    // Tensor extents beyond EOF (header untouched).
    for cut in [4, 40] {
        assert!(TransformerNet::load_checkpoint(&bytes[..bytes.len() - cut]).is_err());
    }
    // A self-consistent claim of a huge net with no tensors at all.
    let mut huge = crate::ckpt::begin("ferrum-checkpoint");
    for k in ["vocab", "context", "embed", "heads", "hidden", "blocks"] {
        crate::ckpt::put_u32(&mut huge, k, 1 << 30);
    }
    crate::ckpt::put_bool(&mut huge, "qat", false);
    crate::ckpt::put_bool(&mut huge, "tie", false);
    crate::ckpt::put_u64(&mut huge, "step", 0);
    crate::ckpt::put_u64(&mut huge, "rng", 1);
    assert!(TransformerNet::load_checkpoint(&huge.into_bytes()).is_err());
}
