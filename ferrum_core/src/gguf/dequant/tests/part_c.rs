use super::*;

#[test]
fn dequant_q5_k_low_and_high_bits() {
    let build = |qh: u8| {
        let mut raw = Vec::new();
        raw.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        raw.extend_from_slice(&f32_to_f16(0.0).to_le_bytes());
        raw.extend_from_slice(&K_SCALES_D2_M0);
        raw.extend_from_slice(&[qh; QK_K / 8]); // 32 bytes qh
        raw.extend_from_slice(&[0x33u8; QK_K / 2]); // qs nibble = 3
        raw
    };
    // No high bit: value = 1.0·3 = 3.0.
    for &v in &dequant_q5_k(&build(0x00), QK_K).unwrap() {
        assert!((v - 3.0).abs() < 1e-3, "q5_k low {v}");
    }
    // Every high bit set: value = 1.0·(3 + 16) = 19.0.
    for &v in &dequant_q5_k(&build(0xFF), QK_K).unwrap() {
        assert!((v - 19.0).abs() < 1e-3, "q5_k high {v}");
    }
}

#[test]
fn f16_special_values() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x8000), 0.0); // negative zero
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
    assert!(f16_to_f32(0x7E00).is_nan());
    // Smallest positive subnormal = 2^-24.
    let sub = f16_to_f32(0x0001);
    assert!(sub > 0.0 && (sub - 2f32.powi(-24)).abs() < 1e-12);
}

#[test]
fn k_quant_dequantizers_reject_data_shorter_than_the_element_count() {
    // One whole block holds 256 weights; asking for 257 must fail loudly.
    assert!(dequant_q2_k(&[0u8; 84], 257).is_err());
    assert!(dequant_q3_k(&[0u8; 110], 257).is_err());
    assert_eq!(dequant_q2_k(&[0u8; 84], 256).unwrap().len(), 256);
    assert_eq!(dequant_q3_k(&[0u8; 110], 256).unwrap().len(), 256);
}

#[test]
fn dequant_q3_k_unpacks_high_scale_bits_per_ggml_layout() {
    // Regression: ggml packs high 2 bits of scale j into sc[8 + j % 4] at bit 2*(j / 4).
    let mut raw = vec![0u8; 110];
    raw[..32].fill(0xFF); // hmask all 1 -> qv = low (no -4)
    raw[32..96].fill(0x55); // qs all 2-bit value 1 -> qv = 1
    let mut expected_scales = [0i32; 16];
    for j in 0..16 {
        let s = (j as i32 * 3 + 5) & 63; // distinct 6-bit values across all 16 sub-blocks
        expected_scales[j] = s;
        let lo = (s & 0xF) as u8;
        let hi = ((s >> 4) & 3) as u8;
        if j < 8 {
            raw[96 + j] |= lo;
        } else {
            raw[96 + j - 8] |= lo << 4;
        }
        raw[96 + 8 + j % 4] |= hi << (2 * (j / 4));
    }
    raw[108..110].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    let out = dequant_q3_k(&raw, QK_K).unwrap();
    for (j, &s) in expected_scales.iter().enumerate() {
        let want = (s - 32) as f32;
        assert!(
            (out[j * 16] - want).abs() < 1e-3,
            "sub-block {j}: got {} want {want}",
            out[j * 16]
        );
    }
}
