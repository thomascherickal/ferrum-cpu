use super::*;

pub(in super::super) fn dequant_q5_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK_K;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let dmin = f16_to_f32(c.u16()?);
        let scales = c.take(12)?;
        let qh = c.take(QK_K / 8)?; // 32 bytes of high bits
        let qs = c.take(QK_K / 2)?; // 128 bytes of low nibbles
        let base = blk * QK_K;
        let (mut y, mut q_off, mut is) = (0usize, 0usize, 0usize);
        let (mut u1, mut u2) = (1u8, 2u8);
        while y < QK_K {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (d1, mn1) = (d * sc1 as f32, dmin * m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let (d2, mn2) = (d * sc2 as f32, dmin * m2 as f32);
            for l in 0..32 {
                let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[base + y + l] = d1 * ((qs[q_off + l] & 0x0F) as i32 + hi1) as f32 - mn1;
                out[base + y + 32 + l] = d2 * ((qs[q_off + l] >> 4) as i32 + hi2) as f32 - mn2;
            }
            y += 64;
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(out)
}

pub(in super::super) fn dequant_q6_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK_K;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let ql = c.take(QK_K / 2)?; // 128 bytes, lower 4 bits
        let qh = c.take(QK_K / 4)?; // 64 bytes, upper 2 bits
        let scales = c.take(QK_K / 16)?; // 16 signed scales
        let d = f16_to_f32(c.u16()?);
        let base = blk * QK_K;
        // Two 128-wide halves; ql/qh/scales advance by 64/32/8 per half.
        for half in 0..2 {
            let (qlo, qho, sco, oo) = (half * 64, half * 32, half * 8, base + half * 128);
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[qlo + l] & 0x0F) as i32 | ((qh[qho + l] & 3) as i32) << 4) - 32;
                let q2 = ((ql[qlo + l + 32] & 0x0F) as i32
                    | (((qh[qho + l] >> 2) & 3) as i32) << 4)
                    - 32;
                let q3 = ((ql[qlo + l] >> 4) as i32 | (((qh[qho + l] >> 4) & 3) as i32) << 4) - 32;
                let q4 =
                    ((ql[qlo + l + 32] >> 4) as i32 | (((qh[qho + l] >> 6) & 3) as i32) << 4) - 32;
                let sc = |k: usize| (scales[sco + k] as i8) as f32;
                out[oo + l] = d * sc(is) * q1 as f32;
                out[oo + l + 32] = d * sc(is + 2) * q2 as f32;
                out[oo + l + 64] = d * sc(is + 4) * q3 as f32;
                out[oo + l + 96] = d * sc(is + 6) * q4 as f32;
            }
        }
    }
    Ok(out)
}
