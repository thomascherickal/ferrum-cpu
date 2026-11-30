use super::*;

/// Pack 8 six-bit sub-block scales and mins into the 12-byte layout that
/// [`crate::gguf::get_scale_min_k4`] reads back. Exact inverse of that function.
pub(super) fn put_scale_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = sc[j] & 63;
        q[j + 4] = m[j] & 63;
    }
    for j in 4..8 {
        q[j + 4] = (sc[j] & 0x0F) | ((m[j] & 0x0F) << 4);
        q[j - 4] |= (sc[j] >> 4) << 6; // top 2 bits of the 6-bit scale
        q[j] |= (m[j] >> 4) << 6; // top 2 bits of the 6-bit min
    }
    q
}

/// Q4_K: per 256-element super-block, 8 sub-blocks of 32. Each sub-block gets an
/// affine (scale, min) chosen to cover its [lo, hi]; those reals are then
/// quantized to 6-bit via super-block `d`/`dmin`. Decode: `d*sc_s*q - dmin*m_s`.
pub(in super::super) fn enc_q4_k(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() / QK_K * Q4_K_BLOCK);
    for sblk in data.chunks_exact(QK_K) {
        // 1. Per sub-block real scale/min covering [lo, hi], with min >= 0.
        let mut scale_r = [0.0f32; 8];
        let mut min_r = [0.0f32; 8];
        for s in 0..8 {
            let seg = &sblk[s * 32..s * 32 + 32];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in seg {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let min = if lo < 0.0 { -lo } else { 0.0 }; // >= 0
            let base = -min; // <= 0
            let scale = (hi - base) / 15.0;
            scale_r[s] = if scale > 0.0 { scale } else { 0.0 };
            min_r[s] = min;
        }
        // 2. Super-block factors and 6-bit sub-block codes.
        let dmax = scale_r.iter().cloned().fold(0.0f32, f32::max);
        let mmax = min_r.iter().cloned().fold(0.0f32, f32::max);
        let d = dmax / 63.0;
        let dmin = mmax / 63.0;
        let (mut sc, mut m) = ([0u8; 8], [0u8; 8]);
        for s in 0..8 {
            sc[s] = if d > 0.0 {
                ((scale_r[s] / d).round() as i32).clamp(0, 63) as u8
            } else {
                0
            };
            m[s] = if dmin > 0.0 {
                ((min_r[s] / dmin).round() as i32).clamp(0, 63) as u8
            } else {
                0
            };
        }
        // 3. Quantize each element against the ACTUAL reconstructed scale/min.
        let mut qs = [0u8; QK_K / 2];
        for s in 0..8 {
            let a_scale = d * sc[s] as f32;
            let a_min = dmin * m[s] as f32;
            for l in 0..32 {
                let x = sblk[s * 32 + l];
                let q = if a_scale > 0.0 {
                    (((x + a_min) / a_scale).round() as i32).clamp(0, 15) as u8
                } else {
                    0
                };
                let byte = 32 * (s / 2) + l;
                if s % 2 == 0 {
                    qs[byte] |= q;
                } else {
                    qs[byte] |= q << 4;
                }
            }
        }
        // 4. Emit: d, dmin (f16), 12-byte packed scales, 128-byte qs.
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        o.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
        o.extend_from_slice(&put_scale_min_k4(&sc, &m));
        o.extend_from_slice(&qs);
    }
    o
}
