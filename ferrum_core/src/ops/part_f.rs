use super::*;

/// Element-wise sum of two identically-shaped tensors.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape != b.shape {
        return Err(InferError::DimMismatch(format!(
            "add: shapes {:?} and {:?} differ",
            a.shape, b.shape
        )));
    }
    vprintln!("[ops::add] shapes {:?} + {:?}", a.shape, b.shape);
    let data = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
    Tensor::new(a.shape.clone(), data)
}

/// Transpose a rank-2 tensor: `[r,c] → [c,r]`.
pub fn transpose(m: &Tensor) -> Result<Tensor> {
    let (r, c) = m.matrix_dims()?;
    vprintln!("[ops::transpose] [{},{}] → [{},{}]", r, c, c, r);
    let mut out = vec![0.0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = m.data[i * c + j];
        }
    }
    Tensor::matrix(c, r, out)
}

/// Sum a [rows, cols] matrix along axis-0 → a length-cols vector.
pub fn sum_axis0(m: &Tensor) -> Result<Tensor> {
    let (rows, cols) = m.matrix_dims()?;
    vprintln!("[ops::sum_axis0] [{},{}] → [{}]", rows, cols, cols);
    let mut out = vec![0.0f32; cols];
    for i in 0..rows {
        let base = i * cols;
        #[allow(clippy::needless_range_loop)]
        for j in 0..cols {
            out[j] += m.data[base + j];
        }
    }
    Ok(Tensor::vector(out))
}

/// Scale all elements by a scalar.
pub fn scale(t: &Tensor, s: f32) -> Tensor {
    vprintln!("[ops::scale] shape={:?}, scalar={:.6}", t.shape, s);
    t.map(|x| x * s)
}

/// Element-wise (Hadamard) product of two identically-shaped tensors.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape != b.shape {
        return Err(InferError::DimMismatch(format!(
            "mul: shapes {:?} and {:?} differ",
            a.shape, b.shape
        )));
    }
    vprintln!("[ops::mul] shapes {:?} ⊙ {:?}", a.shape, b.shape);
    let data = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();
    Tensor::new(a.shape.clone(), data)
}

/// Index of the largest value in each row → one class label per example.
pub fn argmax_rows(matrix: &Tensor) -> Result<Vec<usize>> {
    let (rows, cols) = matrix.matrix_dims()?;
    vprintln!("[ops::argmax_rows] [{},{}]", rows, cols);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let base = r * cols;
        let best = (0..cols)
            .max_by(|&a, &b| matrix.data[base + a].total_cmp(&matrix.data[base + b]))
            .unwrap_or(0);
        out.push(best);
    }
    Ok(out)
}
