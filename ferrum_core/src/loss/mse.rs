//! Mean-squared-error loss for regression.
use crate::error::{InferError, Result};
use crate::verbose;

/// MSE loss + gradient for regression.
/// `preds` shape [batch, 1], `targets` raw normalised values.
/// Returns (mean_loss, dL/d_preds) also shape [batch, 1].
pub fn mse(preds: &crate::tensor::Tensor, targets: &[f32]) -> Result<(f32, crate::tensor::Tensor)> {
    let (batch, cols) = preds.matrix_dims()?;
    if cols != 1 {
        return Err(InferError::DimMismatch(format!(
            "MSE expects 1 output col, got {cols}"
        )));
    }
    if targets.len() != batch {
        return Err(InferError::DimMismatch(format!(
            "{} targets for batch {batch}",
            targets.len()
        )));
    }
    vprintln!("[loss::mse] batch={}", batch);

    let inv = 1.0 / batch as f32;
    let mut loss = 0.0f32;
    let mut grad = vec![0.0f32; batch];
    for i in 0..batch {
        let diff = preds.data[i] - targets[i];
        loss += diff * diff;
        grad[i] = 2.0 * diff * inv;

        if verbose::is_verbose() && batch <= 16 {
            vprintln!(
                "[loss::mse]   sample[{}]: pred={:.6}, target={:.6}, diff={:.6}",
                i,
                preds.data[i],
                targets[i],
                diff
            );
        }
    }

    let mean_loss = loss * inv;
    vprintln!("[loss::mse] mean_loss={:.6}", mean_loss);

    if verbose::is_verbose() {
        if mean_loss.is_nan() {
            crate::verbose::log_line("[ferrum_core::WARN] ⚠️  MSE returned NaN loss!");
        }
        let (gmin, gmax, gmean) = verbose::stats(&grad);
        vprintln!(
            "[loss::mse] gradient stats: min={:.6e}, max={:.6e}, mean={:.6e}",
            gmin,
            gmax,
            gmean
        );
    }

    Ok((mean_loss, crate::tensor::Tensor::matrix(batch, 1, grad)?))
}
