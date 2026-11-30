use super::*;

/// Matrix multiply: `[m,k] × [k,n] → [m,n]`. Uses i-k-j loop order for cache
/// friendliness: the innermost loop walks contiguous memory in b and the output.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (m, ka) = a.matrix_dims()?;
    let (kb, n) = b.matrix_dims()?;
    if ka != kb {
        return Err(InferError::DimMismatch(format!(
            "matmul: [{m},{ka}] × [{kb},{n}] — inner dims disagree"
        )));
    }
    vprintln!(
        "[ops::matmul] [{},{}] × [{},{}] → [{},{}]",
        m,
        ka,
        kb,
        n,
        m,
        n
    );
    // Split the output rows across CPU threads when the workload is large
    // enough (see `matmul_rows`); otherwise compute serially with no copy. Each
    // output row depends only on `a`'s matching row and all of `b`, so the
    // per-element arithmetic is identical regardless of the split.
    let out = matmul_rows(&a.data, &b.data, None, (m, ka, n));
    if verbose::is_verbose() {
        verbose::check_nan_inf(&out, &format!("ops::matmul result [{m},{n}]"));
    }
    Tensor::matrix(m, n, out)
}

/// Affine layer `y = x·W + b` with the bias **fused into the matmul epilogue**
/// (Opt#3): the output is allocated once and initialised to the bias row, then
/// the products accumulate onto it — no separate `add_bias` pass and no
/// intermediate clone (the old `add_bias(matmul(..), b)` did two allocations and
/// a full copy per call, hundreds of times per generated token).
///
/// `weight` is `[k, n]` (`k = in_features`, `n = out_features`), `bias` length
/// `n`. Bit-identical to `add_bias(&matmul(input, weight)?, bias)`.
pub fn linear_forward(input: &Tensor, weight: &Tensor, bias: &[f32]) -> Result<Tensor> {
    let (m, k) = input.matrix_dims()?;
    let (kb, n) = weight.matrix_dims()?;
    if k != kb {
        return Err(InferError::DimMismatch(format!(
            "linear_forward: input width {k} ≠ weight rows {kb}"
        )));
    }
    if bias.len() != n {
        return Err(InferError::DimMismatch(format!(
            "linear_forward: bias length {} ≠ out_features {n}",
            bias.len()
        )));
    }
    // Accumulate the products from zero, then add the bias as an epilogue over
    // the *same* buffer. This drops the intermediate tensor + clone that the old
    // `add_bias(matmul(..))` allocated (the Opt#3 win) while keeping the bias
    // added last — so the result is bit-for-bit identical, not merely close.
    let out = matmul_rows(&input.data, &weight.data, Some(bias), (m, k, n));
    if verbose::is_verbose() {
        verbose::check_nan_inf(&out, &format!("ops::linear_forward result [{m},{n}]"));
    }
    Tensor::matrix(m, n, out)
}
