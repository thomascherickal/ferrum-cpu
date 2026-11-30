use super::*;

/// Convert an IEEE-754 half (`u16`) to `f32` (normals, subnormals, inf/NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal f16: value = mant · 2⁻²⁴. Normalize so bit 10 (the hidden
            // 1) is set, tracking the exponent from the subnormal base −14.
            let mut m = mant;
            let mut e = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f32_exp = (e + 127) as u32;
            (sign << 31) | (f32_exp << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        // Inf / NaN.
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        let f32_exp = (exp - 15 + 127) as u32;
        (sign << 31) | (f32_exp << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub(in super::super) fn dequant_q8_0(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let qs = c.take(QK)?;
        for (j, &q) in qs.iter().enumerate() {
            out[blk * QK + j] = d * (q as i8) as f32;
        }
    }
    Ok(out)
}

pub(in super::super) fn dequant_q8_1(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let _s = f16_to_f32(c.u16()?); // block sum (for dot products); unused here
        let qs = c.take(QK)?;
        for (j, &q) in qs.iter().enumerate() {
            out[blk * QK + j] = d * (q as i8) as f32;
        }
    }
    Ok(out)
}

pub(in super::super) fn dequant_q4_0(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let qs = c.take(QK / 2)?;
        for (j, &byte) in qs.iter().enumerate() {
            // Low nibble → element j, high nibble → element j+16; centered at 8.
            let x0 = (byte & 0x0F) as i32 - 8;
            let x1 = (byte >> 4) as i32 - 8;
            out[blk * QK + j] = d * x0 as f32;
            out[blk * QK + j + QK / 2] = d * x1 as f32;
        }
    }
    Ok(out)
}

pub(in super::super) fn dequant_q4_1(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let nb = n / QK;
    let mut out = vec![0.0f32; n];
    let mut c = Cur::new(raw);
    for blk in 0..nb {
        let d = f16_to_f32(c.u16()?);
        let m = f16_to_f32(c.u16()?);
        let qs = c.take(QK / 2)?;
        for (j, &byte) in qs.iter().enumerate() {
            let x0 = (byte & 0x0F) as f32;
            let x1 = (byte >> 4) as f32;
            out[blk * QK + j] = d * x0 + m;
            out[blk * QK + j + QK / 2] = d * x1 + m;
        }
    }
    Ok(out)
}
