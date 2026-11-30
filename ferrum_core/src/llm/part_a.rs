use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// RMSNorm
// ─────────────────────────────────────────────────────────────────────────────
/// Root-mean-square layer norm: `y = x / sqrt(mean(x²) + eps) · weight`. Unlike
/// [`crate::layer::LayerNorm`] there is no mean subtraction and no bias.
#[derive(Clone, Debug)]
pub struct RmsNorm {
    /// Per-channel scale, one value per model dimension.
    pub weight: Vec<f32>,
    pub(super) eps: f32,
}

impl RmsNorm {
    /// Build from the scale `weight` and the epsilon added to the mean square.
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }

    /// Width the norm expects (the length of `weight`).
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Normalize one row of length `dim` into `out` (length `dim`).
    pub fn forward_row(&self, x: &[f32], out: &mut [f32]) {
        let dim = self.weight.len();
        let ms = x.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + self.eps).sqrt();
        for i in 0..dim {
            out[i] = x[i] * inv * self.weight[i];
        }
    }

    /// Normalize every row of a `[rows, dim]` tensor.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, cols) = x.matrix_dims()?;
        if cols != self.weight.len() {
            return Err(InferError::DimMismatch(format!(
                "RmsNorm expects width {}, got {cols}",
                self.weight.len()
            )));
        }
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let (xs, os) = (
                &x.data[r * cols..(r + 1) * cols],
                &mut out[r * cols..(r + 1) * cols],
            );
            self.forward_row(xs, os);
        }
        Tensor::matrix(rows, cols, out)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Rotary position embeddings (RoPE)
// ─────────────────────────────────────────────────────────────────────────────
/// Which pairing RoPE rotates. Llama/Qwen GGUF checkpoints are converted for
/// [`RopeType::Norm`] (interleaved adjacent pairs); HF in-memory weights use
/// [`RopeType::Neox`] (split halves). The two are not interchangeable for a
/// given set of weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeType {
    /// Rotate interleaved pairs `(2i, 2i+1)` — llama.cpp `NORM`.
    Norm,
    /// Rotate split halves `(i, i + d/2)` — GPT-NeoX / HF `rotate_half`.
    Neox,
}

/// RoPE frequency scaling read from GGUF metadata, as llama.cpp's `ggml_rope_ext`
/// applies it: frequency `i` turns by `theta = (pos · base^(−2i/rope_dim) / freq_factors[i])
/// · (1 / linear_factor)`. [`RopeScaling::default`] (no factors, linear factor 1) is
/// unscaled RoPE, bit for bit (dividing or multiplying by exactly 1.0 is exact).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeScaling {
    /// Per-frequency divisors from the `rope_freqs.weight` tensor (Llama 3.1/3.2),
    /// `rope_dim / 2` long; empty means none.
    pub freq_factors: Vec<f32>,
    /// `{arch}.rope.scaling.factor` of `linear` scaling: positions are divided by it
    /// (llama.cpp's `freq_scale = 1 / factor`). 1.0 is no scaling.
    pub linear_factor: f32,
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self {
            freq_factors: Vec::new(),
            linear_factor: 1.0,
        }
    }
}
