use super::*;

#[test]
fn dequant_q2_k_scales_and_mins() {
    // qs = 0x55 → every 2-bit q = 1. d = 1.0, dmin = 0.5 (f16-exact).
    // scales[i] = i | ((15 - i) << 4) → y over group i = 1·i − 0.5·(15 − i).
    let mut b = vec![0u8; Q2_K_BLOCK];
    for (i, s) in b[..16].iter_mut().enumerate() {
        *s = (i as u8) | (((15 - i) as u8) << 4);
    }
    for q in &mut b[16..80] {
        *q = 0x55;
    }
    b[80..82].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    b[82..84].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let y = dequant_q2_k(&b, 256).unwrap();
    for (g, chunk) in y.chunks_exact(16).enumerate() {
        let expect = 1.0 * g as f32 - 0.5 * (15 - g) as f32;
        for v in chunk {
            assert!((v - expect).abs() < 1e-3, "group {g}: {v} vs {expect}");
        }
    }
}

#[test]
fn dequant_q3_k_high_bit_offsets() {
    // qs = 0x55 (low bits = 1). All 16 scales = 34 → dl = d·2. d = 1.0.
    // hmask all 0xFF → q = 1 → y = 2. hmask all 0 → q = 1−4 = −3 → y = −6.
    let mut b = vec![0u8; Q3_K_BLOCK];
    for q in &mut b[32..96] {
        *q = 0x55;
    }
    // scales all = 34 = 0b100010: low nibble 2 in bytes 0–7 (both nibbles),
    // top bits 0b10 for every j in bytes 8–11 (0b10101010 = 0xAA).
    for j in 0..8 {
        b[96 + j] = 0x22;
    }
    for j in 8..12 {
        b[96 + j] = 0xAA;
    }
    b[108..110].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    for h in &mut b[..32] {
        *h = 0xFF;
    }
    let y = dequant_q3_k(&b, 256).unwrap();
    for v in &y {
        assert!((v - 2.0).abs() < 1e-3, "set-bit case: {v}");
    }
    for h in &mut b[..32] {
        *h = 0;
    }
    let y = dequant_q3_k(&b, 256).unwrap();
    for v in &y {
        assert!((v + 6.0).abs() < 1e-3, "clear-bit case: {v}");
    }
}

#[test]
fn dequant_q6_k_constant_block() {
    // ql nibbles = 8, qh 2-bit fields = 2 ⇒ q = (8|2<<4) − 32 = 8.
    // scales = 2, d = 0.5 ⇒ every value = 0.5·2·8 = 8.0.
    let mut raw = vec![0x88u8; QK_K / 2];
    raw.extend_from_slice(&[0xAAu8; QK_K / 4]);
    raw.extend(std::iter::repeat_n(2i8 as u8, QK_K / 16));
    raw.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let out = dequant_q6_k(&raw, QK_K).unwrap();
    assert_eq!(out.len(), QK_K);
    for &v in &out {
        assert!((v - 8.0).abs() < 1e-3, "q6_k got {v}");
    }
}

#[test]
fn get_scale_min_k4_unpacks_all_subblocks() {
    for j in 0..8 {
        let (d, m) = get_scale_min_k4(j, &K_SCALES_D2_M0);
        assert_eq!((d, m), (2, 0), "sub-block {j}");
    }
}

#[test]
fn dequant_q4_k_constant_block() {
    // d·sc = 0.5·2 = 1.0, min = 0, nibble = 3 ⇒ every value = 3.0.
    let mut raw = Vec::new();
    raw.extend_from_slice(&f32_to_f16(0.5).to_le_bytes()); // d
    raw.extend_from_slice(&f32_to_f16(0.0).to_le_bytes()); // dmin
    raw.extend_from_slice(&K_SCALES_D2_M0);
    raw.extend_from_slice(&[0x33u8; QK_K / 2]); // qs: both nibbles = 3
    let out = dequant_q4_k(&raw, QK_K).unwrap();
    for &v in &out {
        assert!((v - 3.0).abs() < 1e-3, "q4_k got {v}");
    }
}
