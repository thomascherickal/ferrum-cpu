use super::*;

/// The bias-free head path (`matmul_bwd`, plain `matmul` in `forward`) must
/// be bit-identical to the old zero-bias `linear_*` route it replaced.
#[test]
fn bias_free_head_path_matches_linear_with_zero_bias() {
    let x = Tensor::matrix(3, 2, vec![0.5, -1.0, 2.0, 0.25, -0.75, 1.5]).unwrap();
    let w = Tensor::matrix(2, 4, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]).unwrap();
    let dy = Tensor::matrix(3, 4, (0..12).map(|i| (i as f32 - 5.0) * 0.1).collect()).unwrap();
    let zero = Tensor::vector(vec![0.0; 4]);
    assert_eq!(
        ops::matmul(&x, &w).unwrap().data,
        linear_fwd(&x, &w, &zero).unwrap().data
    );
    let (dw, dx) = matmul_bwd(&x, &w, &dy).unwrap();
    let (dw2, db2, dx2) = linear_bwd(&x, &w, &dy).unwrap();
    assert_eq!((dw.data, dx.data), (dw2.data, dx2.data));
    assert_eq!(db2.data.len(), 4, "linear_bwd still returns the bias grad");
    // End to end: the net's logits are exactly xW of the final norm.
    let mut rng = Rng::new(5);
    let net = TransformerNet::new(7, 4, 8, 2, 16, 1, &mut rng).unwrap();
    let (logits, cache) = net.forward(&[1, 2, 3, 4]).unwrap();
    assert_eq!(
        logits.data,
        ops::matmul(&cache.norm_f, &net.head_w.data).unwrap().data
    );
}

/// `to_inference_snapped` must equal the old clone-then-snap export bit for
/// bit, leave the masters alone, and not carry gradients or Adam state.
#[test]
fn snapped_export_matches_full_clone_and_keeps_masters() {
    for tie in [false, true] {
        let mut rng = Rng::new(17);
        let mut net = TransformerNet::new(8, 4, 32, 2, 64, 2, &mut rng).unwrap();
        net.set_weight_tying(tie);
        net.set_qat(true);
        let tokens: Vec<usize> = (0..120).map(|i| (i * 7) % 8).collect();
        let adam = Adam::new(0.01);
        for _ in 0..3 {
            train_transformer_epoch(&mut net, &tokens, 4, &adam, &mut rng).unwrap();
        }
        let masters = net.snapshot_weights();
        let mut full = net.clone();
        full.fake_quantize_weights();
        let want = full.to_inference().unwrap();
        let got = net.to_inference_snapped().unwrap();
        let x = Tensor::matrix(1, 4, vec![0.0, 3.0, 5.0, 7.0]).unwrap();
        assert_eq!(
            got.forward(&x).unwrap().data,
            want.forward(&x).unwrap().data
        );
        assert_eq!(
            net.snapshot_weights(),
            masters,
            "masters must not be snapped"
        );
        // Without QAT it is a plain export.
        net.set_qat(false);
        let plain = net.to_inference().unwrap();
        assert_eq!(
            net.to_inference_snapped()
                .unwrap()
                .forward(&x)
                .unwrap()
                .data,
            plain.forward(&x).unwrap().data
        );
    }
    // The copy really is weights-only.
    let mut rng = Rng::new(1);
    let net = TransformerNet::new(8, 4, 32, 2, 64, 1, &mut rng).unwrap();
    let mut w = net.weights_only();
    for p in w.params_mut_all() {
        assert_eq!((p.grad.numel(), p.m.numel(), p.v.numel()), (0, 0, 0));
        assert!(p.data.numel() > 0);
    }
}

/// A net whose tensors disagree with its dimensions cannot be exported: each
/// layer's constructor rejects it and the error reaches the caller.
#[test]
fn to_inference_rejects_inconsistent_weights() {
    let fresh = || TransformerNet::new(6, 4, 8, 2, 12, 1, &mut Rng::new(2)).unwrap();
    assert!(fresh().to_inference().is_ok());
    let mut net = fresh();
    net.tok_emb.data.data.pop();
    assert!(net.to_inference().is_err());
    let mut net = fresh();
    net.blocks[0].f2_b.data.data.pop();
    assert!(net.to_inference().is_err());
    let mut net = fresh();
    net.lnf_g.data.data.pop();
    assert!(net.to_inference().is_err());
    let mut net = fresh();
    net.head_w.data.data.pop();
    assert!(net.to_inference().is_err());
}
