use super::*;

#[test]
fn f32_to_f16_is_exact_inverse_of_f16_to_f32() {
    // For every representable f16 bit pattern, encoding its f32 value must
    // return the same bits. NaNs are canonicalized; ±0 compared by bits.
    for h in 0u32..=0xFFFF {
        let h = h as u16;
        let exp = (h >> 10) & 0x1F;
        let mant = h & 0x3FF;
        if exp == 0x1F && mant != 0 {
            continue; // skip NaN encodings (many bit patterns, one canonical out)
        }
        let f = f16_to_f32(h);
        assert_eq!(f32_to_f16(f), h, "roundtrip failed for f16 bits {h:#06x}");
    }
}

#[test]
fn f32_to_f16_spot_values() {
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-2.0), 0xC000);
    assert_eq!(f32_to_f16(65504.0), 0x7BFF); // max normal f16
    assert_eq!(f32_to_f16(1e5), 0x7C00); // overflow → +Inf
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
}

#[test]
fn enc_f32_is_exact() {
    use crate::gguf::GGML_F32;
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let back = dequant_via_reader(&x, GGML_F32, &[64]);
    assert_eq!(back, x);
}

#[test]
fn enc_f16_within_half_ulp() {
    use crate::gguf::GGML_F16;
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
    let back = dequant_via_reader(&x, GGML_F16, &[64]);
    // Each value within f16 relative resolution near this magnitude.
    assert!(max_abs_err(&x, &back) < 0.001);
}

#[test]
fn enc_q8_0_within_block_bound() {
    use crate::gguf::GGML_Q8_0;
    let x: Vec<f32> = (0..64).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
    let back = dequant_via_reader(&x, GGML_Q8_0, &[64]);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax / 127.0 + 1e-4);
}

#[test]
fn enc_q8_0_layout_and_reader_decode_equal_qat_snap_exactly() {
    use crate::gguf::GGML_Q8_0;
    // positive, negative, zero and outlier blocks
    let mut x: Vec<f32> = (0..32 * 4)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
        .collect();
    x[32..64].fill(0.0);
    x[64..96].iter_mut().for_each(|v| *v = -v.abs());
    x[100] = 900.0;
    let bytes = encode_tensor(&x, GGML_Q8_0).unwrap();
    assert_eq!(
        bytes.len(),
        4 * 34,
        "34 bytes per block: f16 scale + 32 x i8"
    );
    for (b, blk) in bytes.chunks_exact(34).enumerate() {
        let (d16, q) = crate::quant::q8_0_block(&x[b * 32..(b + 1) * 32]);
        assert_eq!(
            u16::from_le_bytes([blk[0], blk[1]]),
            d16,
            "scale of block {b}"
        );
        let got: Vec<i8> = blk[2..].iter().map(|&v| v as i8).collect();
        assert_eq!(got, q.to_vec(), "quants of block {b}");
    }
    assert_eq!(&bytes[34..36], &[0, 0], "all-zero block has a zero scale");
    // what llama.cpp reads back is bit-identical to what QAT trains against
    let back = dequant_via_reader(&x, GGML_Q8_0, &[128]);
    let mut snapped = x.clone();
    crate::quant::fake_quantize_q8_0_rows(&mut snapped, 128);
    assert_eq!(back, snapped);
}

#[test]
fn enc_q8_1_within_block_bound() {
    use crate::gguf::GGML_Q8_1;
    let x: Vec<f32> = (0..64).map(|i| ((i * 5) % 11) as f32 - 5.0).collect();
    let back = dequant_via_reader(&x, GGML_Q8_1, &[64]);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(max_abs_err(&x, &back) <= amax / 127.0 + 1e-4);
}
