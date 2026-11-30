//! Per-row layer normalisation.
use crate::error::{InferError, Result};
use crate::layer::Layer;
use crate::tensor::Tensor;
use crate::verbose;
use std::any::Any;

/// Layer Normalization: y = (x - mean) / sqrt(var + eps) * gamma + beta.
pub struct LayerNorm {
    /// Scale (gamma), shape `[dim]`.
    pub gamma: Tensor, // scale, shape [dim]
    /// Shift (beta), shape `[dim]`.
    pub beta: Tensor, // shift, shape [dim]
    dim: usize,
}

impl LayerNorm {
    /// Build from `gamma` and `beta`, both of length `dim`; errors if either length differs.
    pub fn new(dim: usize, gamma: Vec<f32>, beta: Vec<f32>) -> Result<Self> {
        if gamma.len() != dim || beta.len() != dim {
            return Err(InferError::DimMismatch(format!(
                "LayerNorm weights len {}/{} != dim {}",
                gamma.len(),
                beta.len(),
                dim
            )));
        }
        vprintln!("[layer::LayerNorm::new] dim={}", dim);
        Ok(Self {
            gamma: Tensor::vector(gamma),
            beta: Tensor::vector(beta),
            dim,
        })
    }
    /// Width of each normalised row.
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl Layer for LayerNorm {
    fn num_params(&self) -> usize {
        self.gamma.numel() + self.beta.numel()
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let (rows, cols) = input.matrix_dims()?;
        if cols != self.dim {
            return Err(InferError::DimMismatch(format!(
                "LayerNorm expects width {}, got {}",
                self.dim, cols
            )));
        }
        vprintln!("[layer::LayerNorm::forward] [{},{}]", rows, cols);
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let base = r * cols;
            let row_slice = &input.data[base..base + cols];
            let mean = row_slice.iter().sum::<f32>() / cols as f32;
            let var = row_slice.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / cols as f32;
            let std = (var + 1e-5).sqrt();

            if verbose::is_verbose() && rows <= 8 {
                vprintln!(
                    "[layer::LayerNorm::forward]   row[{}]: mean={:.6}, var={:.6}, std={:.6}",
                    r,
                    mean,
                    var,
                    std
                );
            }

            for c in 0..cols {
                out[base + c] =
                    ((row_slice[c] - mean) / std) * self.gamma.data[c] + self.beta.data[c];
            }
        }
        if verbose::is_verbose() {
            verbose::check_nan_inf(&out, "LayerNorm output");
        }
        Tensor::matrix(rows, cols, out)
    }
    fn name(&self) -> String {
        format!("LayerNorm({})", self.dim)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests;
