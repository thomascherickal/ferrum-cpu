use super::*;

/// Q5_0 (`f16 d`, 4-byte `qh`, 16 bytes `qs`; value `(q-16)*d`) and Q5_1 (adds
/// `f16 m`; value `q*d+m`). `q` is the 4-bit nibble plus bit `j` (first half) /
/// bit `j+16` (second half) of `qh` as the fifth bit, as in ggml.
pub(in super::super) fn dequant_q5(raw: &[u8], n: usize, with_min: bool) -> Result<Vec<f32>> {
    let nb = n / QK;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let m = if with_min { f16_to_f32(c.u16()?) } else { 0.0 };
        let qh = c.take(4)?;
        let qh = u32::from_le_bytes([qh[0], qh[1], qh[2], qh[3]]);
        let qs = c.take(QK / 2)?;
        for (j, &byte) in qs.iter().enumerate() {
            let x0 = ((byte & 0x0F) as u32 | (((qh >> j) & 1) << 4)) as i32;
            let x1 = ((byte >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32;
            let (v0, v1) = if with_min {
                (d * x0 as f32 + m, d * x1 as f32 + m)
            } else {
                (d * (x0 - 16) as f32, d * (x1 - 16) as f32)
            };
            out[blk * QK + j] = v0;
            out[blk * QK + j + QK / 2] = v1;
        }
    }
    Ok(out)
}

/// Unpack the 6-bit scale `d` and min `m` for sub-block `j` (0..8) from the
/// 12-byte packed `scales` of a Q4_K/Q5_K super-block (ggml `get_scale_min_k4`).
#[inline]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

pub(in super::super) fn dequant_q4_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK_K;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let dmin = f16_to_f32(c.u16()?);
        let scales = c.take(12)?;
        let qs = c.take(QK_K / 2)?; // 128 bytes
        let base = blk * QK_K;
        let (mut y, mut q_off, mut is) = (0usize, 0usize, 0usize);
        while y < QK_K {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (d1, mn1) = (d * sc1 as f32, dmin * m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let (d2, mn2) = (d * sc2 as f32, dmin * m2 as f32);
            for l in 0..32 {
                out[base + y + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - mn1;
                out[base + y + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - mn2;
            }
            y += 64;
            q_off += 32;
            is += 2;
        }
    }
    Ok(out)
}
