use super::*;

impl QWeight {
    /// Number of bytes packed per row (int4 rounds `cols` up to a whole byte).
    #[inline]
    pub fn row_bytes(&self) -> usize {
        match self.kind {
            QKind::Int8 => self.cols,
            QKind::Int4 => self.cols.div_ceil(2),
        }
    }

    /// Total resident bytes (packed weights + `f32` scales) — the quantity that
    /// bounds decode bandwidth.
    pub fn resident_bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }

    /// Quantize a row-major `[rows, cols]` f32 matrix per row.
    pub fn from_f32(data: &[f32], rows: usize, cols: usize, kind: QKind) -> Self {
        debug_assert_eq!(data.len(), rows * cols, "QWeight::from_f32 shape mismatch");
        let mut scales = Vec::with_capacity(rows);
        let q = match kind {
            QKind::Int8 => {
                let mut q = vec![0u8; rows * cols];
                for r in 0..rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let scale = int8_scale(row);
                    scales.push(scale);
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let out = &mut q[r * cols..(r + 1) * cols];
                    for (o, &v) in out.iter_mut().zip(row) {
                        *o = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                    }
                }
                q
            }
            QKind::Int4 => {
                let half = cols.div_ceil(2);
                let row_bytes = half;
                let mut q = vec![0u8; rows * row_bytes];
                for r in 0..rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = amax / INT4_MAX;
                    scales.push(scale);
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let dst = &mut q[r * row_bytes..(r + 1) * row_bytes];
                    // Split-half: column c<half → byte c low nibble; column
                    // c≥half → byte (c-half) high nibble. Keeps each nibble lane
                    // on a contiguous column range (see the `q` field docs).
                    for (c, &v) in row.iter().enumerate() {
                        let qi = (v * inv).round().clamp(-INT4_MAX, INT4_MAX) as i32;
                        let nib = (qi & 0x0F) as u8;
                        if c < half {
                            dst[c] = (dst[c] & 0xF0) | nib;
                        } else {
                            dst[c - half] = (dst[c - half] & 0x0F) | (nib << 4);
                        }
                    }
                }
                q
            }
        };
        Self {
            rows,
            cols,
            kind,
            scales,
            q,
        }
    }

    /// Sign-extend a 4-bit nibble (`0..=15`) to `-8..=7`.
    #[inline(always)]
    pub fn nibble_to_i8(nib: u8) -> i8 {
        ((nib as i8) << 4) >> 4
    }
}
