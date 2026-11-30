use super::*;

#[test]
fn encode_tensor_rejects_ragged_quantized() {
    use crate::gguf::GGML_Q8_0;
    // 20 is not a multiple of QK=32.
    let x = vec![0.0f32; 20];
    assert!(encode_tensor(&x, GGML_Q8_0).is_err());
}

#[test]
fn enc_q4_0_within_block_bound() {
    use crate::gguf::GGML_Q4_0;
    let x: Vec<f32> = (0..64).map(|i| ((i * 3) % 17) as f32 - 8.0).collect();
    let back = dequant_via_reader(&x, GGML_Q4_0, &[64]);
    // Symmetric 4-bit: 15 levels across [-amax, amax] → step ≈ amax/7.5.
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax / 7.0 + 1e-4);
}

#[test]
fn enc_q4_1_within_block_bound() {
    use crate::gguf::GGML_Q4_1;
    let x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let back = dequant_via_reader(&x, GGML_Q4_1, &[64]);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    assert!(max_abs_err(&x, &back) <= (hi - lo) / 15.0 + 1e-4);
}

#[test]
fn f32_to_f16_handles_nan_ties_and_rounding_overflow() {
    // NaN keeps its sign and becomes a canonical quiet NaN; infinities map to f16 infinities.
    assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
    assert_eq!(f32_to_f16(-f32::NAN), 0xFE00);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
    // Largest finite half is 65504; 65520 is the tie that rounds (to even) up into infinity.
    assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16(65520.0), 0x7C00);
    assert_eq!(f32_to_f16(1.0e9), 0x7C00);
    // 1.5 * 2^-24 is a tie between the subnormals 1 and 2: ties-to-even picks 2.
    assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 2);
    // Below half the smallest subnormal flushes to signed zero.
    assert_eq!(f32_to_f16(2f32.powi(-26)), 0);
    assert_eq!(f32_to_f16(-(2f32.powi(-26))), 0x8000);
    // A normal value just above a tie rounds up.
    assert_eq!(f32_to_f16(f32::from_bits(0x3F80_1001)), 0x3C01);
}

#[test]
fn encode_tensor_rejects_unsupported_ggml_types() {
    let e = encode_tensor(&[0.0; 32], 99).unwrap_err();
    assert!(e.to_string().contains("unsupported ggml type 99"), "{e}");
}
