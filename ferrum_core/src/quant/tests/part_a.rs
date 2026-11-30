use super::*;

#[test]
fn q8_0_block_matches_llama_cpp_reference() {
    let x: Vec<f32> = (0..32).map(|i| ((i as f32) - 15.5) * 0.37).collect();
    let (d16, q) = q8_0_block(&x);
    let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let d = amax / 127.0;
    assert_eq!(d16, crate::gguf_write::f32_to_f16(d));
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(q[i] as f32, (v * (1.0 / d)).round());
    }
    let zeros = q8_0_block(&[0.0; 32]);
    assert_eq!(zeros.1, [0i8; 32]);
}

#[test]
fn q8_0_snap_is_a_fixed_point_of_encode_decode() {
    let mut w: Vec<f32> = (0..96 * 40)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
        .collect();
    fake_quantize_q8_0_cols(&mut w, 96, 40);
    let once = w.clone();
    fake_quantize_q8_0_cols(&mut w, 96, 40);
    assert_eq!(w, once, "snapping twice must not move values");
}

#[test]
fn q8_0_block_rounds_half_away_from_zero_and_pins_amax_to_127() {
    // amax = 127 -> d = 1 exactly, so q = round(x) with ties away from zero (C roundf).
    let mut x = [0.0f32; 32];
    x[..8].copy_from_slice(&[127.0, 0.5, 1.5, -0.5, -2.5, 2.4999, -126.5, 0.49]);
    let (d16, q) = q8_0_block(&x);
    assert_eq!(crate::gguf::f16_to_f32(d16), 1.0);
    assert_eq!(&q[..8], &[127, 1, 2, -1, -3, 2, -127, 0]);
    assert!(q[8..].iter().all(|&v| v == 0));
}

#[test]
fn q8_0_block_negative_extreme_all_negative_and_single_outlier() {
    let mut neg = [-0.01f32; 32];
    neg[7] = -3.0;
    let (d16, q) = q8_0_block(&neg);
    assert_eq!(
        q[7], -127,
        "the largest-magnitude (negative) value maps to -127"
    );
    assert!(q.iter().all(|&v| v <= 0));
    let d = crate::gguf::f16_to_f32(d16);
    assert!(
        (d - 3.0 / 127.0).abs() < 3.0 / 127.0 * 1e-3,
        "f16 scale ~ amax/127: {d}"
    );
    // one outlier crushes the small values to the 0/-1 bins
    assert_eq!(q[0], (-0.01f32 * (1.0 / (3.0 / 127.0))).round() as i8);
    let mut pos = [0.0f32; 32];
    pos[31] = 5.0;
    let (_, q) = q8_0_block(&pos);
    assert_eq!((q[31], q[..31].iter().all(|&v| v == 0)), (127, true));
}

#[test]
fn q8_0_all_zero_block_has_zero_scale_and_snaps_to_zero_without_nan() {
    let (d16, q) = q8_0_block(&[0.0; 32]);
    assert_eq!((d16, q), (0, [0i8; 32]));
    let mut w = vec![0.0f32; 64];
    fake_quantize_q8_0_rows(&mut w, 32);
    assert!(w.iter().all(|&v| v == 0.0 && v.is_finite()));
    // sub-f16-range block: the stored scale underflows to 0 -> snaps to zero, never NaN
    let mut tiny = vec![1e-30f32; 32];
    fake_quantize_q8_0_rows(&mut tiny, 32);
    assert!(tiny.iter().all(|v| v.is_finite()), "{tiny:?}");
}

#[test]
fn q8_0_snap_equals_q_times_f16_scale_and_blocks_are_independent() {
    // two blocks with very different magnitudes keep their own scales
    let mut w: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.001).collect();
    w.extend((0..32).map(|i| (i as f32 - 16.0) * 100.0));
    let orig = w.clone();
    fake_quantize_q8_0_rows(&mut w, 64);
    for b in 0..2 {
        let src = &orig[b * 32..(b + 1) * 32];
        let (d16, q) = q8_0_block(src);
        let d = crate::gguf::f16_to_f32(d16);
        for k in 0..32 {
            assert_eq!(w[b * 32 + k], q[k] as f32 * d, "block {b} elem {k}");
        }
        let amax = src.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        for k in 0..32 {
            assert!((w[b * 32 + k] - src[k]).abs() <= amax / 127.0 * 0.51 + amax * 1e-3);
        }
    }
}
