use super::*;

#[test]
fn estimate_from_dims_equals_the_net_method_and_rejects_oversize() {
    for (v, c, e, h, hid, b, w, bs, sh) in [
        (30, 8, 16, 2, 32, 1, 100, 4, 1),
        (512, 64, 32, 4, 64, 3, 1000, 16, 4),
        (6, 4, 8, 2, 16, 2, 1, 99, 8),
    ] {
        let net = TransformerNet::new(v, c, e, h, hid, b, &mut Rng::new(1)).unwrap();
        assert_eq!(
            TransformerNet::estimate_train_peak_bytes(v, c, e, h, hid, b, w, bs, sh).unwrap(),
            net.train_peak_bytes(w, bs, sh)
        );
    }
    assert!(
        TransformerNet::estimate_train_peak_bytes(1 << 30, 1 << 30, 1 << 30, 1, 1, 1, 1, 1, 1)
            .is_err()
    );
}

#[test]
fn param_lens_match_real_nets_and_detect_overflow() {
    for (v, c, e, h, hid, b) in [
        (6, 4, 8, 2, 16, 2),
        (30, 8, 16, 2, 32, 1),
        (5, 3, 4, 1, 7, 3),
    ] {
        let net = TransformerNet::new(v, c, e, h, hid, b, &mut Rng::new(1)).unwrap();
        let real: Vec<usize> = net.params_all().iter().map(|p| p.data.data.len()).collect();
        assert_eq!(TransformerNet::param_lens(v, c, e, hid, b), Some(real));
    }
    let big = usize::MAX / 2;
    // u64-based literal: `1 << 40` / `1 << 62` do not fit a 32-bit usize.
    let huge = usize::try_from(1u64 << 40).unwrap_or(usize::MAX);
    let huger = usize::try_from(1u64 << 62).unwrap_or(usize::MAX);
    for args in [
        (big, 1, 4, 1, 1),
        (1, big, 4, 1, 1),
        (1, 1, big, 1, 1),
        (1, 1, huge, 1, 1),
        (1, 1, 4, huger, 1),
    ] {
        let (v, c, e, hid, b) = args;
        assert_eq!(
            TransformerNet::param_lens(v, c, e, hid, b),
            None,
            "{args:?}"
        );
    }
}

#[test]
fn train_peak_bytes_scales_with_batch_clamps_to_windows_and_saturates() {
    let net = TransformerNet::new(100, 16, 32, 4, 64, 2, &mut Rng::new(1)).unwrap();
    let fixed = net.num_params() * 16;
    // One shard, one sequence: weights + optimizer + activations.
    let one = net.train_peak_bytes(1000, 1, 1);
    let ten = net.train_peak_bytes(1000, 10, 1);
    assert!(one > fixed && ten > one);
    assert_eq!(
        (ten - fixed) / (one - fixed),
        10,
        "activations are linear in batch"
    );
    // A batch larger than the epoch's windows counts only the windows.
    assert_eq!(
        net.train_peak_bytes(3, 1 << 40, 1),
        net.train_peak_bytes(3, 3, 1)
    );
    // Each extra shard adds a net clone + gradient (8 B/param).
    assert_eq!(
        net.train_peak_bytes(1000, 1, 3) - one,
        2 * net.num_params() * 8
    );
    // 0 windows is treated as 1; absurd inputs saturate instead of wrapping.
    assert_eq!(net.train_peak_bytes(0, 5, 1), net.train_peak_bytes(1, 5, 1));
    assert_eq!(net.train_peak_bytes(usize::MAX, usize::MAX, 1), usize::MAX);
    // Attention scores grow with the square of the context.
    let long = TransformerNet::new(100, 4096, 32, 4, 64, 2, &mut Rng::new(1)).unwrap();
    let short = TransformerNet::new(100, 64, 32, 4, 64, 2, &mut Rng::new(1)).unwrap();
    assert!(long.train_peak_bytes(10_000, 1, 1) > 64 * short.train_peak_bytes(10_000, 1, 1) / 4);
}

#[test]
fn zero_width_dims_are_rejected_up_front() {
    let mut r = Rng::new(1);
    for (v, c, e, h, hid, b) in [
        (8, 4, 0, 1, 16, 1), // embed 0 (heads 1 divides 0)
        (8, 4, 8, 2, 0, 1),  // hidden 0
        (0, 4, 8, 2, 16, 1),
        (8, 0, 8, 2, 16, 1),
        (8, 4, 8, 2, 16, 0),
    ] {
        let err = TransformerNet::new(v, c, e, h, hid, b, &mut r)
            .err()
            .unwrap();
        assert!(err.to_string().contains("must be > 0"), "{err}");
    }
}
