use super::*;

impl QWeight {
    /// Dequantize one row into `out` (length `cols`). Used by tests and the
    /// f32 fallback; the hot kernels read `q`/`scales` directly.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let scale = self.scales[r];
        match self.kind {
            QKind::Int8 => {
                let src = &self.q[r * self.cols..(r + 1) * self.cols];
                for (o, &b) in out.iter_mut().zip(src) {
                    *o = (b as i8) as f32 * scale;
                }
            }
            QKind::Int4 => {
                let half = self.cols.div_ceil(2);
                let rb = self.row_bytes();
                let src = &self.q[r * rb..(r + 1) * rb];
                // Split-half layout (see the `q` field docs).
                for c in 0..self.cols {
                    let nib = if c < half {
                        src[c] & 0x0F
                    } else {
                        src[c - half] >> 4
                    };
                    out[c] = Self::nibble_to_i8(nib) as f32 * scale;
                }
            }
        }
    }

    /// Materialize the whole matrix back to a row-major f32 `Vec` (for
    /// serialization fallback or debugging — not the hot path).
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let s = r * self.cols;
            self.dequant_row(r, &mut out[s..s + self.cols]);
        }
        out
    }
}

/// Q8_0 block size (values per f16 scale).
pub const Q8_0_BLOCK: usize = 32;

/// Quantize one block exactly like llama.cpp's `quantize_row_q8_0_ref`:
/// `d = amax/127`; `q = round(x * (1/d))`; stored scale = `f16(d)`.
/// Single source of truth for both the GGUF writer and QAT.
pub fn q8_0_block(x: &[f32]) -> (u16, [i8; 32]) {
    let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut q = [0i8; 32];
    for (qi, &v) in q.iter_mut().zip(x) {
        *qi = (v * id).round() as i8; // saturating cast; |v*id| <= 127 (+eps)
    }
    (crate::gguf_write::f32_to_f16(d), q)
}

/// True when a matrix with GGML row length `ne0` is stored Q8_0 (else F32).
pub fn q8_0_eligible(ne0: usize) -> bool {
    ne0.is_multiple_of(Q8_0_BLOCK)
}

/// Snap one block onto the values llama.cpp reads back (`q * f16(d)`).
pub(super) fn snap_q8_0_block(x: &mut [f32]) {
    let (d16, q) = q8_0_block(x);
    let d = crate::gguf::f16_to_f32(d16);
    for (v, &qi) in x.iter_mut().zip(&q) {
        *v = qi as f32 * d;
    }
}

/// Snap a GGML-row-contiguous tensor (rows of length `ne0`, `ne0 % 32 == 0`)
/// onto its Q8_0 values in place. Ineligible `ne0` leaves the data untouched.
pub fn fake_quantize_q8_0_rows(data: &mut [f32], ne0: usize) {
    if !q8_0_eligible(ne0) || ne0 == 0 {
        return;
    }
    for blk in data.chunks_exact_mut(Q8_0_BLOCK) {
        snap_q8_0_block(blk);
    }
}
