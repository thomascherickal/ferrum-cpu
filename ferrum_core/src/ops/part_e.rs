use super::*;

/// Affine layer `y = x·W + b` where `W` is an **in-memory quantized** weight
/// (int8 / int4) consumed directly — never expanded to f32 (Opt#1). This is the
/// kernel that makes 1B/3B fit and stream less: a 1B int4 layer reads ⅛ the
/// bytes of f32. Bias is fused like [`linear_forward`].
///
/// The single-token decode case (`m == 1`) is split across the worker pool by
/// **output column** (Opt#2), so the autoregressive hot path — which `matmul`'s
/// row split leaves on one core — finally uses every core. The split is
/// deterministic: each output element is reduced entirely within one worker, so
/// the result does not depend on the thread count.
pub fn qlinear(input: &Tensor, w: &Arc<QWeight>, bias: &[f32]) -> Result<Tensor> {
    let (m, k) = input.matrix_dims()?;
    if k != w.rows {
        return Err(InferError::DimMismatch(format!(
            "qlinear: input width {k} ≠ weight rows {}",
            w.rows
        )));
    }
    let n = w.cols;
    if bias.len() != n {
        return Err(InferError::DimMismatch(format!(
            "qlinear: bias length {} ≠ out_features {n}",
            bias.len()
        )));
    }
    // Fold the per-row weight scale into the activations once: a'[i,p] =
    // x[i,p]·scale[p]. Cost m·k — negligible against the m·k·n contraction.
    let mut a = input.data.clone();
    for i in 0..m {
        let base = i * k;
        for (p, s) in w.scales.iter().enumerate().take(k) {
            a[base + p] *= *s;
        }
    }

    let out = if m == 1 && crate::parallel::should_parallelize_1d(n, k) {
        let a_arc = Arc::<[f32]>::from(a.as_slice());
        let bias_arc = Arc::<[f32]>::from(bias);
        let w = Arc::clone(w);
        crate::parallel::run_1d(n, 64, move |j0, j1, block| {
            for (idx, j) in (j0..j1).enumerate() {
                block[idx] = bias_arc[j];
            }
            qaccum_cols(&a_arc, &w, j0, j1, block);
        })
    } else if m >= 2
        && crate::parallel::should_parallelize(m, m.saturating_mul(k).saturating_mul(n))
    {
        let a_arc = Arc::<[f32]>::from(a.as_slice());
        let bias_arc = Arc::<[f32]>::from(bias);
        let w = Arc::clone(w);
        crate::parallel::run(m, n, move |r0, r1, block| {
            for i in r0..r1 {
                let o = &mut block[(i - r0) * n..(i - r0) * n + n];
                o.copy_from_slice(&bias_arc);
                qaccum_cols(&a_arc[i * k..i * k + k], &w, 0, n, o);
            }
        })
    } else {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let o = &mut out[i * n..i * n + n];
            o.copy_from_slice(bias);
            qaccum_cols(&a[i * k..i * k + k], w, 0, n, o);
        }
        out
    };
    if verbose::is_verbose() {
        verbose::check_nan_inf(&out, &format!("ops::qlinear result [{m},{n}]"));
    }
    Tensor::matrix(m, n, out)
}

/// Add a bias vector of length `cols` to every row of a [rows, cols] matrix.
pub fn add_bias(matrix: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let (rows, cols) = matrix.matrix_dims()?;
    if bias.numel() != cols {
        return Err(InferError::DimMismatch(format!(
            "bias length {} ≠ matrix cols {cols}",
            bias.numel()
        )));
    }
    vprintln!("[ops::add_bias] [{},{}] + bias[{}]", rows, cols, cols);
    let mut out = matrix.data.clone();
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            out[base + c] += bias.data[c];
        }
    }
    if verbose::is_verbose() {
        verbose::check_nan_inf(&out, "ops::add_bias result");
    }
    Tensor::matrix(rows, cols, out)
}
