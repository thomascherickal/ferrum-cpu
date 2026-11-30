use super::*;

/// Snap a Ferrum `[in, out]` row-major weight as GGUF stores it (GGML
/// `ne0 = in`: Q8_0 blocks run down each column). Ineligible `rows_in` is a no-op.
pub fn fake_quantize_q8_0_cols(data: &mut [f32], rows_in: usize, cols_out: usize) {
    if !q8_0_eligible(rows_in) || rows_in == 0 {
        return;
    }
    let mut buf = [0.0f32; Q8_0_BLOCK];
    for j in 0..cols_out {
        for i0 in (0..rows_in).step_by(Q8_0_BLOCK) {
            for (k, b) in buf.iter_mut().enumerate() {
                *b = data[(i0 + k) * cols_out + j];
            }
            snap_q8_0_block(&mut buf);
            for (k, b) in buf.iter().enumerate() {
                data[(i0 + k) * cols_out + j] = *b;
            }
        }
    }
}
