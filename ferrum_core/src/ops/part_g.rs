use super::*;

/// Row-wise softmax → probability distribution per row.
pub fn softmax_rows(m: &Tensor) -> Result<Tensor> {
    let (rows, cols) = m.matrix_dims()?;
    vprintln!("[ops::softmax_rows] [{},{}]", rows, cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let max = m.data[base..base + cols]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for c in 0..cols {
            let e = (m.data[base + c] - max).exp();
            out[base + c] = e;
            sum += e;
        }
        for c in 0..cols {
            out[base + c] /= sum;
        }
    }
    if verbose::is_verbose() {
        verbose::check_nan_inf(&out, "ops::softmax_rows result");
    }
    Tensor::matrix(rows, cols, out)
}
