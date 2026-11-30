use super::*;

/// Q8_1: like Q8_0 plus a per-block sum `s = d * Σq` (f16). The reader ignores
/// `s` on decode, but ggml stores it, so we compute it faithfully.
pub(super) fn enc_q8_1(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() / QK * (2 + 2 + QK));
    for blk in data.chunks_exact(QK) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; QK];
        let mut sum = 0i32;
        for (j, &x) in blk.iter().enumerate() {
            let q = (x * id).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            sum += q as i32;
        }
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        o.extend_from_slice(&f32_to_f16(d * sum as f32).to_le_bytes());
        for &q in &qs {
            o.push(q as u8);
        }
    }
    o
}

/// Q4_0: per 32-element block, `d = max/-8` where `max` is the value of largest
/// magnitude; `q = round(x/d)+8` clamped to 0..15. Elements `j` and `j+16` share
/// byte `j` (low/high nibble). Decode is `d * (q - 8)`.
pub(super) fn enc_q4_0(data: &[f32]) -> Vec<u8> {
    let half = QK / 2;
    let mut o = Vec::with_capacity(data.len() / QK * (2 + half));
    for blk in data.chunks_exact(QK) {
        // Pick the extreme value (largest |x|) to anchor the scale, as ggml does.
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &x in blk {
            if x.abs() > amax {
                amax = x.abs();
                max = x;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..half {
            let q0 = ((blk[j] * id + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((blk[j + half] * id + 8.5) as i32).clamp(0, 15) as u8;
            o.push(q0 | (q1 << 4));
        }
    }
    o
}

/// Q4_1: per 32-element block, `d = (max-min)/15`, `q = round((x-min)/d)` in
/// 0..15, storing `d` and `min` (both f16). Decode is `d * q + min`.
pub(super) fn enc_q4_1(data: &[f32]) -> Vec<u8> {
    let half = QK / 2;
    let mut o = Vec::with_capacity(data.len() / QK * (2 + 2 + half));
    for blk in data.chunks_exact(QK) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &x in blk {
            lo = lo.min(x);
            hi = hi.max(x);
        }
        let d = (hi - lo) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        o.extend_from_slice(&f32_to_f16(lo).to_le_bytes());
        for j in 0..half {
            let q0 = (((blk[j] - lo) * id + 0.5) as i32).clamp(0, 15) as u8;
            let q1 = (((blk[j + half] - lo) * id + 0.5) as i32).clamp(0, 15) as u8;
            o.push(q0 | (q1 << 4));
        }
    }
    o
}
