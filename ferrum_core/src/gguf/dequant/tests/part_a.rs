use super::*;

#[test]
fn f16_roundtrip_of_simple_values() {
    for &v in &[0.0f32, 1.0, -1.0, 0.5, -2.5, 16.0] {
        let h = f32_to_f16(v);
        assert!((f16_to_f32(h) - v).abs() < 1e-3, "f16 {v}");
    }
}

#[test]
fn dequant_q8_1_block() {
    let d = 0.5f32;
    let mut raw = Vec::new();
    raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    raw.extend_from_slice(&f32_to_f16(0.0).to_le_bytes()); // s (unused)
    for i in 0..QK as i32 {
        raw.push(((i - 16) as i8) as u8);
    }
    let out = dequant_q8_1(&raw, QK).unwrap();
    for (i, &o) in out.iter().enumerate() {
        assert!((o - d * (i as i32 - 16) as f32).abs() < 1e-3);
    }
}

#[test]
fn dequant_q4_1_block() {
    let (d, m) = (0.25f32, 1.0f32);
    let mut raw = Vec::new();
    raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    raw.extend_from_slice(&f32_to_f16(m).to_le_bytes());
    // nibble j → lo, nibble j+16 → hi.
    let los: Vec<u8> = (0..16).map(|j| (j % 15) as u8).collect();
    let his: Vec<u8> = (0..16).map(|j| ((j + 3) % 15) as u8).collect();
    for j in 0..16 {
        raw.push((his[j] << 4) | los[j]);
    }
    let out = dequant_q4_1(&raw, QK).unwrap();
    for j in 0..16 {
        assert!((out[j] - (d * los[j] as f32 + m)).abs() < 1e-3);
        assert!((out[j + 16] - (d * his[j] as f32 + m)).abs() < 1e-3);
    }
}

#[test]
fn dequant_q5_high_bit_and_sizing() {
    // qh bit j sets the 5th bit of element j; bit j+16 of element j+16.
    let qh: u32 = (1 << 0) | (1 << 17);
    let mut raw = Vec::new();
    raw.extend_from_slice(&f32_to_f16(2.0).to_le_bytes());
    raw.extend_from_slice(&qh.to_le_bytes());
    raw.extend_from_slice(&[0x21u8; 16]); // lo 1, hi 2
    let q5_0 = dequant_q5(&raw, QK, false).unwrap();
    assert_eq!(q5_0[0], 2.0 * (17 - 16) as f32); // 1 + 16
    assert_eq!(q5_0[1], 2.0 * (1 - 16) as f32);
    assert_eq!(q5_0[17], 2.0 * (18 - 16) as f32); // 2 + 16
    assert_eq!(q5_0[16], 2.0 * (2 - 16) as f32);
    raw.splice(2..2, f32_to_f16(0.5).to_le_bytes()); // d, m, qh, qs
    let q5_1 = dequant_q5(&raw, QK, true).unwrap();
    assert_eq!(q5_1[0], 2.0 * 17.0 + 0.5);
    assert_eq!(q5_1[17], 2.0 * 18.0 + 0.5);
    assert_eq!(type_nbytes(GGML_Q5_0, 64).unwrap(), 2 * 22);
    assert_eq!(type_nbytes(GGML_Q5_1, 64).unwrap(), 2 * 24);
    assert!(type_nbytes(GGML_Q5_0, 30).is_err());
    // Truncated data errors instead of panicking.
    assert!(dequant_q5(&raw[..10], QK, true).is_err());
}

#[test]
fn k_quant_block_sizes() {
    assert_eq!(type_nbytes(GGML_Q4_K, QK_K).unwrap(), Q4_K_BLOCK); // 144
    assert_eq!(type_nbytes(GGML_Q5_K, QK_K).unwrap(), Q5_K_BLOCK); // 176
    assert_eq!(type_nbytes(GGML_Q6_K, QK_K).unwrap(), Q6_K_BLOCK); // 210
    assert!(type_nbytes(GGML_Q4_K, 200).is_err()); // not a multiple of 256
}

#[test]
fn q2k_q3k_block_sizes() {
    assert_eq!(type_nbytes(GGML_Q2_K, QK_K).unwrap(), Q2_K_BLOCK); // 84
    assert_eq!(type_nbytes(GGML_Q3_K, QK_K).unwrap(), Q3_K_BLOCK); // 110
    assert!(type_nbytes(GGML_Q2_K, 200).is_err());
}
