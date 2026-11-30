use super::put_scale_min_k4;
use crate::gguf::QK_K;
use crate::gguf_write::test_support::{dequant_via_reader, max_abs_err};

#[test]
fn put_scale_min_k4_inverts_get_scale_min_k4() {
    use crate::gguf::get_scale_min_k4;
    // Distinct 6-bit values per sub-block, exercising all bit positions.
    let sc = [1u8, 2, 3, 62, 33, 40, 63, 17];
    let m = [7u8, 8, 63, 4, 21, 60, 1, 34];
    let packed = put_scale_min_k4(&sc, &m);
    for j in 0..8 {
        let (d, mn) = get_scale_min_k4(j, &packed);
        assert_eq!(d, sc[j], "scale mismatch at sub-block {j}");
        assert_eq!(mn, m[j], "min mismatch at sub-block {j}");
    }
}

#[test]
fn enc_q4_k_constant_block_is_near_exact() {
    use crate::gguf::GGML_Q4_K;
    for &c in &[0.5f32, -0.75, 0.0] {
        let x = vec![c; QK_K];
        let back = dequant_via_reader(&x, GGML_Q4_K, &[QK_K as u64]);
        let err = max_abs_err(&x, &back);
        assert!(err <= c.abs() * 0.02 + 1e-3, "c={c} err={err}");
    }
}

#[test]
#[allow(clippy::excessive_precision)]
fn enc_q4_k_within_bound() {
    use crate::gguf::GGML_Q4_K;
    // Deterministic pseudo-random-ish values in [-1, 1].
    let x: Vec<f32> = (0..QK_K)
        .map(|i| ((i as f32 * 12.9898).sin() * 43758.5453).fract() * 2.0 - 1.0)
        .collect();
    let back = dequant_via_reader(&x, GGML_Q4_K, &[QK_K as u64]);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax * 0.15, "q4_k error too high");
}

#[test]
fn enc_q5_k_constant_block_is_near_exact() {
    use crate::gguf::GGML_Q5_K;
    for &c in &[0.5f32, -0.75] {
        let x = vec![c; QK_K];
        let back = dequant_via_reader(&x, GGML_Q5_K, &[QK_K as u64]);
        assert!(max_abs_err(&x, &back) <= c.abs() * 0.02 + 1e-3, "c={c}");
    }
}

#[test]
#[allow(clippy::excessive_precision)]
fn enc_q5_k_within_bound() {
    use crate::gguf::GGML_Q5_K;
    let x: Vec<f32> = (0..QK_K)
        .map(|i| ((i as f32 * 7.13).sin() * 1234.5).fract() * 2.0 - 1.0)
        .collect();
    let back = dequant_via_reader(&x, GGML_Q5_K, &[QK_K as u64]);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax * 0.10, "q5_k error too high");
}

#[test]
fn enc_q6_k_constant_block_is_near_exact() {
    use crate::gguf::GGML_Q6_K;
    for &c in &[0.5f32, -0.75] {
        let x = vec![c; QK_K];
        let back = dequant_via_reader(&x, GGML_Q6_K, &[QK_K as u64]);
        assert!(max_abs_err(&x, &back) <= c.abs() * 0.02 + 1e-3, "c={c}");
    }
}

#[test]
#[allow(clippy::excessive_precision)]
fn enc_q6_k_within_bound() {
    use crate::gguf::GGML_Q6_K;
    let x: Vec<f32> = (0..QK_K)
        .map(|i| ((i as f32 * 3.7).cos() * 987.65).fract() * 2.0 - 1.0)
        .collect();
    let back = dequant_via_reader(&x, GGML_Q6_K, &[QK_K as u64]);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax * 0.05, "q6_k error too high");
}

#[test]
fn enc_q6_k_all_zero_block_decodes_to_zeros() {
    use crate::gguf::GGML_Q6_K;
    let x = vec![0.0f32; QK_K];
    let back = dequant_via_reader(&x, GGML_Q6_K, &[QK_K as u64]);
    assert_eq!(back, x);
}
