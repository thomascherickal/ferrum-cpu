use super::*;

/// Decoupled weight decay shrinks weight matrices but never biases or
/// LayerNorm parameters (rank-1).
#[test]
fn weight_decay_decays_matrices_only() {
    let mut rng = Rng::new(1);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng).unwrap();
    net.set_weight_decay(0.1);
    assert!((net.weight_decay() - 0.1).abs() < 1e-9);
    // Known values; zero gradients so only weight decay acts.
    for v in net.tok_emb.data.data.iter_mut() {
        *v = 2.0;
    } // 2-D weight
    for v in net.blocks[0].f1_b.data.data.iter_mut() {
        *v = 2.0;
    } // 1-D bias
    for v in net.lnf_g.data.data.iter_mut() {
        *v = 2.0;
    } // 1-D LN gain
    net.zero_grad();
    let adam = Adam::new(0.5); // lr; decay coefficient comes from the net
    net.step(&adam).unwrap();
    // Weight matrix: 2 − 0.5·0.1·2 = 1.9
    assert!(
        (net.tok_emb.data.data[0] - 1.9).abs() < 1e-5,
        "tok_emb not decayed"
    );
    // Bias and LN gain untouched.
    assert!(
        (net.blocks[0].f1_b.data.data[0] - 2.0).abs() < 1e-6,
        "bias was decayed"
    );
    assert!(
        (net.lnf_g.data.data[0] - 2.0).abs() < 1e-6,
        "LN gain was decayed"
    );
}

#[test]
fn weight_decay_trains_and_shrinks_weight_matrices() {
    let base = {
        let mut r = Rng::new(7);
        TransformerNet::new(6, 4, 8, 2, 16, 1, &mut r).unwrap()
    };
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.01);
    // L2 norm over the actual weight matrices (where decay applies), not the
    // un-decayed LayerNorm gains/biases.
    let matrix_norm = |net: &TransformerNet| -> f32 {
        let b = &net.blocks[0];
        [
            &b.q_w,
            &b.k_w,
            &b.v_w,
            &b.o_w,
            &b.f1_w,
            &b.f2_w,
            &net.head_w,
            &net.tok_emb,
        ]
        .iter()
        .flat_map(|p| p.data.data.iter())
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
    };

    let mut plain = base.clone();
    let mut rp = Rng::new(3);
    let mut decayed = base.clone();
    decayed.set_weight_decay(0.3);
    let mut rd = Rng::new(3);

    let mut first = f32::NAN;
    let mut last = 0.0;
    for e in 0..30 {
        train_transformer_epoch(&mut plain, &tokens, 8, &adam, &mut rp).unwrap();
        let l = train_transformer_epoch(&mut decayed, &tokens, 8, &adam, &mut rd).unwrap();
        if e == 0 {
            first = l;
        }
        last = l;
    }
    assert!(
        last < first,
        "decayed run should still reduce loss: {first:.4} → {last:.4}"
    );
    let (dn, pn) = (matrix_norm(&decayed), matrix_norm(&plain));
    assert!(dn < pn, "decay should shrink weights: {dn} vs {pn}");
}
