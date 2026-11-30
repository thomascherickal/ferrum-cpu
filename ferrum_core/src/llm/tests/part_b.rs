use super::*;

#[test]
fn rope_freq_factors_divide_each_frequency_as_hand_computed() {
    // head_dim = rope_dim = 4, base 10000: base frequencies are 10000^(-2i/4), i.e.
    // freq_0 = 1 and freq_1 = 0.01. With freq_factors [1, 4] (ggml_rope_ext:
    // theta_i = pos * freq_i / ff_i), x = [1, 0, 1, 0] (Norm pairs (0,1), (2,3))
    // rotates to [cos t0, sin t0, cos t1, sin t1] with t0 = pos, t1 = pos * 0.01 / 4.
    // pos 2: t0 = 2, t1 = 0.005; pos 7: t0 = 7, t1 = 0.0175 (values from libm, f64).
    let want = [
        (2, [-0.416_146_84, 0.909_297_4, 0.999_987_5, 0.004_999_979]),
        (7, [0.753_902_25, 0.656_986_6, 0.999_846_9, 0.017_499_107]),
    ];
    let s = scaled(&[1.0, 4.0], 1.0);
    for (pos, w) in want {
        let mut x = vec![1.0, 0.0, 1.0, 0.0];
        apply_rope(&mut x, 1, 4, 4, pos, 10000.0, RopeType::Norm, &s);
        for (g, w) in x.iter().zip(w) {
            assert!((g - w).abs() < 1e-6, "pos {pos}: {x:?} vs {w}");
        }
        // Neox pairs (0,2), (1,3) see the same angles: [1,1,0,0] -> [cos t0, cos t1, sin t0, sin t1].
        let mut y = vec![1.0, 1.0, 0.0, 0.0];
        apply_rope(&mut y, 1, 4, 4, pos, 10000.0, RopeType::Neox, &s);
        for (g, w) in y.iter().zip([w[0], w[2], w[1], w[3]]) {
            assert!((g - w).abs() < 1e-6, "neox pos {pos}: {y:?}");
        }
    }
}

#[test]
fn linear_factor_two_halves_the_effective_position() {
    let two = scaled(&[], 2.0);
    for rt in [RopeType::Norm, RopeType::Neox] {
        for pos in [2, 6, 10, 64] {
            let mut a = det(8, 9);
            let mut b = a.clone();
            apply_rope(&mut a, 1, 8, 8, pos, 10000.0, rt, &two);
            let half = &RopeScaling::default();
            apply_rope(&mut b, 1, 8, 8, pos / 2, 10000.0, rt, half);
            assert_eq!(a, b, "{rt:?} pos {pos}");
        }
    }
}

#[test]
fn set_rope_scaling_refuses_factors_that_cannot_rotate() {
    let mut m = tiny_model(); // rope_dim 4: two factors
    for (bad, want) in [
        (scaled(&[1.0; 3], 1.0), "expected rope_dim / 2 = 2"),
        (scaled(&[1.0, 0.0], 1.0), "finite and > 0"),
        (scaled(&[1.0, f32::NAN], 1.0), "finite and > 0"),
        (scaled(&[], 0.0), "finite and > 0"),
        (scaled(&[], -2.0), "finite and > 0"),
    ] {
        let e = m.set_rope_scaling(bad).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
    assert_eq!(m.cfg.rope_scaling, RopeScaling::default());
    m.set_rope_scaling(scaled(&[1.0, 4.0], 2.0)).unwrap();
    assert_eq!(m.blocks[1].attn.rope_scaling, m.cfg.rope_scaling);
}

#[test]
fn cached_attention_matches_full_mha() {
    // Multi-head (no GQA): the looped incremental path must equal the
    // independent full causal attention row for row.
    let (dim, seq) = (16, 5);
    let attn = attention(dim, 4, 4, 4, 11);
    let x = Tensor::matrix(seq, dim, det(seq * dim, 21)).unwrap();
    let full = attn.forward_full(&x).unwrap();

    let mut cache = KvLayer::default();
    for t in 0..seq {
        let row = &x.data[t * dim..(t + 1) * dim];
        let inc = attn.forward_one(row, t, &mut cache).unwrap();
        for (d, &got) in inc.iter().enumerate() {
            let want = full.data[t * dim + d];
            assert!((got - want).abs() < 1e-4, "row {t} d{d}: {got} vs {want}");
        }
    }
}

#[test]
fn cached_attention_matches_full_gqa() {
    // Grouped-query attention: 6 query heads share 2 KV heads (group=3).
    let (dim, seq) = (24, 6);
    let attn = attention(dim, 6, 2, 4, 31);
    let x = Tensor::matrix(seq, dim, det(seq * dim, 41)).unwrap();
    let full = attn.forward_full(&x).unwrap();
    let mut cache = KvLayer::default();
    for t in 0..seq {
        let inc = attn
            .forward_one(&x.data[t * dim..(t + 1) * dim], t, &mut cache)
            .unwrap();
        for (d, &got) in inc.iter().enumerate() {
            assert!((got - full.data[t * dim + d]).abs() < 1e-4);
        }
    }
}
