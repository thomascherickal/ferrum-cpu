use super::*;

// ── RMSNorm ───────────────────────────────────────────────────────────────
#[test]
fn rmsnorm_matches_formula() {
    let w = vec![2.0, 0.5, 1.0, 1.5];
    let rn = RmsNorm::new(w.clone(), 1e-6);
    let x = vec![1.0, -2.0, 3.0, 0.5];
    let mut out = vec![0.0; 4];
    rn.forward_row(&x, &mut out);
    let ms = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
    let inv = 1.0 / (ms + 1e-6).sqrt();
    for i in 0..4 {
        assert!((out[i] - x[i] * inv * w[i]).abs() < 1e-6);
    }
}

#[test]
fn rmsnorm_unit_weight_gives_unit_rms() {
    let rn = RmsNorm::new(vec![1.0; 8], 1e-6);
    let x = det(8, 5);
    let mut out = vec![0.0; 8];
    rn.forward_row(&x, &mut out);
    let rms = (out.iter().map(|v| v * v).sum::<f32>() / 8.0).sqrt();
    assert!((rms - 1.0).abs() < 1e-3, "rms={rms}");
}

// ── RoPE ──────────────────────────────────────────────────────────────────
#[test]
fn rope_at_position_zero_is_identity() {
    for rt in [RopeType::Norm, RopeType::Neox] {
        let mut x = det(16, 9);
        let orig = x.clone();
        apply_rope(&mut x, 2, 8, 8, 0, 10000.0, rt, &RopeScaling::default());
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-6, "rope@0 changed values for {rt:?}");
        }
    }
}

#[test]
fn rope_preserves_per_pair_norm() {
    // Each 2-D rotation is orthogonal, so per-head norm is invariant.
    for rt in [RopeType::Norm, RopeType::Neox] {
        let mut x = det(8, 3);
        let n0 = x.iter().map(|v| v * v).sum::<f32>();
        apply_rope(&mut x, 1, 8, 8, 5, 10000.0, rt, &RopeScaling::default());
        let n1 = x.iter().map(|v| v * v).sum::<f32>();
        assert!(
            (n0 - n1).abs() < 1e-4,
            "rope changed norm for {rt:?}: {n0} vs {n1}"
        );
    }
}

#[test]
fn rope_norm_and_neox_differ() {
    let base = det(8, 7);
    let mut a = base.clone();
    let mut b = base.clone();
    apply_rope(
        &mut a,
        1,
        8,
        8,
        3,
        10000.0,
        RopeType::Norm,
        &RopeScaling::default(),
    );
    apply_rope(
        &mut b,
        1,
        8,
        8,
        3,
        10000.0,
        RopeType::Neox,
        &RopeScaling::default(),
    );
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3));
}

#[test]
fn rope_with_unit_factors_is_bit_identical_to_unscaled() {
    let unit = scaled(&[1.0; 4], 1.0);
    for rt in [RopeType::Norm, RopeType::Neox] {
        for pos in [0, 1, 5, 17, 300] {
            let mut a = det(16, 3);
            let mut b = a.clone();
            apply_rope(&mut a, 2, 8, 8, pos, 10000.0, rt, &RopeScaling::default());
            apply_rope(&mut b, 2, 8, 8, pos, 10000.0, rt, &unit);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "{rt:?} pos {pos}");
        }
    }
}
