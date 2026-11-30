use super::*;

/// Q2_K super-block: 16 packed 4-bit (scale, min) pairs, 64 bytes of 2-bit
/// quants, f16 d + f16 dmin. y = d·sc·q − dmin·m, in ggml's 128-element-half
/// scan order (shift 0,2,4,6 over two 16-element runs per shift).
pub(in super::super) fn dequant_q2_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    for block in raw.chunks_exact(Q2_K_BLOCK) {
        let scales = &block[..16];
        let qs = &block[16..16 + 64];
        let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
        let mut is = 0usize;
        for half in 0..2 {
            let q = &qs[32 * half..32 * half + 32];
            for shift in [0u8, 2, 4, 6] {
                for run in 0..2 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for &ql in &q[16 * run..16 * run + 16] {
                        out.push(dl * ((ql >> shift) & 3) as f32 - ml);
                    }
                }
            }
        }
    }
    out.truncate(n);
    if out.len() != n {
        return Err(fmt("Q2_K data shorter than expected"));
    }
    Ok(out)
}

/// Q3_K super-block: 32-byte high-bit mask, 64 bytes of 2-bit low quants,
/// 12 bytes of packed 6-bit scales, f16 d. q = low2 | (¬hbit → −4 offset),
/// y = d·(scale−32)·q, same scan order as Q2_K; the high-bit selector `m`
/// doubles after each shift group.
pub(in super::super) fn dequant_q3_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    for block in raw.chunks_exact(Q3_K_BLOCK) {
        let hmask = &block[..32];
        let qs = &block[32..32 + 64];
        let sc = &block[96..96 + 12];
        let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
        // Unpack 16 six-bit scales from ggml's split encoding.
        let mut scales = [0i8; 16];
        for j in 0..8 {
            scales[j] = (sc[j] & 0xF) as i8;
            scales[j + 8] = (sc[j] >> 4) as i8;
        }
        for j in 0..16 {
            let hi = (sc[8 + j / 4] >> (2 * (j % 4))) & 3;
            scales[j] |= (hi << 4) as i8;
        }
        let mut is = 0usize;
        let mut m: u8 = 1;
        for half in 0..2 {
            let q = &qs[32 * half..32 * half + 32];
            for shift in [0u8, 2, 4, 6] {
                for run in 0..2 {
                    let dl = d * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 16 * run..16 * run + 16 {
                        let low = ((q[l] >> shift) & 3) as i32;
                        let qv = low - if hmask[l] & m != 0 { 0 } else { 4 };
                        out.push(dl * qv as f32);
                    }
                }
                m <<= 1;
            }
        }
    }
    out.truncate(n);
    if out.len() != n {
        return Err(fmt("Q3_K data shorter than expected"));
    }
    Ok(out)
}
