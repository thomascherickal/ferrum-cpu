use super::*;

impl QKind {
    /// Resident bytes for a `rows × cols` matrix in this representation
    /// (excludes the per-row `f32` scales).
    pub fn packed_len(self, rows: usize, cols: usize) -> usize {
        match self {
            QKind::Int8 => rows * cols,
            QKind::Int4 => rows * cols.div_ceil(2),
        }
    }
}

/// A weight matrix kept quantized in memory: `[rows, cols]` row-major with one
/// symmetric scale per row. `rows = in_features`, `cols = out_features`.
///
/// This is what makes a 1B/3B model *fit* and *stream less* on CPU: at int4 a
/// 1B model is ~0.5 GB resident (vs ~3.7 GB as f32) and streams ⅛ the bytes per
/// token. The kernels in [`crate::ops`] consume it directly; it is never
/// expanded back to a full f32 buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct QWeight {
    /// Rows of the matrix.
    pub rows: usize,
    /// Columns of the matrix.
    pub cols: usize,
    /// Int8 or int4.
    pub kind: QKind,
    /// One scale per row (length `rows`).
    pub scales: Vec<f32>,
    /// Packed quantized values. Int8: `rows × cols` bytes (each an `i8`). Int4:
    /// `rows × ceil(cols/2)` bytes in a **split-half** layout — within each row,
    /// byte `b`'s low nibble holds column `b` and its high nibble holds column
    /// `half + b` (`half = ceil(cols/2)`). This maps the two nibble lanes onto two
    /// *contiguous* column ranges, so int4 decode is unit-stride and vectorises
    /// like int8 (the interleaved "even/odd in one byte" layout did not).
    pub q: Vec<u8>,
}
