use super::*;

pub(super) const LN_EPS: f32 = 1e-5; // must match layer::LayerNorm

pub(in super::super) fn linear_fwd(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add_bias(&ops::matmul(x, w)?, b)
}

/// Returns (dW, dx) for y = xW given dy (the bias-free LM head).
pub(in super::super) fn matmul_bwd(
    x: &Tensor,
    w: &Tensor,
    dy: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let dw = ops::matmul(&ops::transpose(x)?, dy)?;
    let dx = ops::matmul(dy, &ops::transpose(w)?)?;
    Ok((dw, dx))
}

/// Returns (dW, db, dx) for y = xW + b given dy.
pub(in super::super) fn linear_bwd(
    x: &Tensor,
    w: &Tensor,
    dy: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (dw, dx) = matmul_bwd(x, w, dy)?;
    let db = ops::sum_axis0(dy)?;
    Ok((dw, db, dx))
}

/// LayerNorm forward. Returns (y, x̂, inv_std) — x̂ and inv_std are needed by
/// the backward pass.
pub(in super::super) fn ln_fwd(
    x: &Tensor,
    g: &Tensor,
    b: &Tensor,
) -> Result<(Tensor, Tensor, Vec<f32>)> {
    let (rows, cols) = x.matrix_dims()?;
    let mut y = vec![0.0f32; rows * cols];
    let mut xhat = vec![0.0f32; rows * cols];
    let mut inv_std = vec![0.0f32; rows];
    // `r` indexes inv_std and derives the row offset for x/y/xhat — an iterator
    // would obscure the per-row math without removing the offset arithmetic.
    #[allow(clippy::needless_range_loop)]
    for r in 0..rows {
        let base = r * cols;
        let row = &x.data[base..base + cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let is = 1.0 / (var + LN_EPS).sqrt();
        inv_std[r] = is;
        for c in 0..cols {
            let xh = (row[c] - mean) * is;
            xhat[base + c] = xh;
            y[base + c] = xh * g.data[c] + b.data[c];
        }
    }
    Ok((
        Tensor::matrix(rows, cols, y)?,
        Tensor::matrix(rows, cols, xhat)?,
        inv_std,
    ))
}
