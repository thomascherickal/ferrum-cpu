use super::*;

/// Q6_K: per 256-element super-block, 16 groups of 16 with signed 6-bit quants
/// (`q ∈ -32..31`) and an `i8` scale per group, all multiplied by a super-block
/// `d` (f16). Decode: `d * scale_g * q`.
pub(in super::super) fn enc_q6_k(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() / QK_K * Q6_K_BLOCK);
    for sblk in data.chunks_exact(QK_K) {
        // 1. Per 16-element group, a real scale mapping amax → q = 31.
        let mut gscale = [0.0f32; 16];
        for g in 0..16 {
            let seg = &sblk[g * 16..g * 16 + 16];
            let amax = seg.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            gscale[g] = amax / 31.0;
        }
        // 2. Super-block d and i8 group scales.
        let dmax = gscale.iter().cloned().fold(0.0f32, f32::max);
        let d = dmax / 127.0;
        let mut scales = [0i8; 16];
        for g in 0..16 {
            scales[g] = if d > 0.0 {
                ((gscale[g] / d).round() as i32).clamp(-127, 127) as i8
            } else {
                0
            };
        }
        // 3. Quantize each element to a signed 6-bit code, stored as u = q + 32.
        let mut u = [0u8; QK_K];
        for g in 0..16 {
            let a = d * scales[g] as f32;
            for l in 0..16 {
                let x = sblk[g * 16 + l];
                let q = if a != 0.0 {
                    ((x / a).round() as i32).clamp(-32, 31)
                } else {
                    0
                };
                u[g * 16 + l] = (q + 32) as u8; // 0..63
            }
        }
        // 4. Pack ql/qh per the reader's two-half layout.
        let mut ql = [0u8; QK_K / 2]; // 128
        let mut qh = [0u8; QK_K / 4]; // 64
        for half in 0..2 {
            let (oo, qlo, qho) = (half * 128, half * 64, half * 32);
            for l in 0..32 {
                let ua = u[oo + l];
                let ub = u[oo + l + 32];
                let uc = u[oo + l + 64];
                let ud = u[oo + l + 96];
                ql[qlo + l] = (ua & 0x0F) | ((uc & 0x0F) << 4);
                ql[qlo + l + 32] = (ub & 0x0F) | ((ud & 0x0F) << 4);
                qh[qho + l] = ((ua >> 4) & 3)
                    | (((ub >> 4) & 3) << 2)
                    | (((uc >> 4) & 3) << 4)
                    | (((ud >> 4) & 3) << 6);
            }
        }
        // 5. Emit: ql, qh, 16 i8 scales, d (f16) — matching the reader's order.
        o.extend_from_slice(&ql);
        o.extend_from_slice(&qh);
        for &s in &scales {
            o.push(s as u8);
        }
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    o
}
