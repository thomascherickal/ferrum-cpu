//! Applying, inverting and (de)serialising a fitted `Normalizer`.
use super::Normalizer;
use crate::error::{InferError, Result};
use crate::tensor::Tensor;

impl Normalizer {
    /// Standardises a matrix; accepts the fitted column count or one fewer (no target column).
    pub fn transform(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, cols) = x.matrix_dims()?;
        vprintln!("[csv::Normalizer::transform] [{},{}]", rows, cols);
        // Allow normalizer to have one extra column for the target (regression).
        if cols != self.means.len() && cols != self.means.len().saturating_sub(1) {
            return Err(InferError::DimMismatch(format!(
                "normalizer has {} cols, input has {cols}",
                self.means.len()
            )));
        }
        let mut out = x.data.clone();
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (x.at(r, c) - self.means[c]) / self.stds[c];
            }
        }
        Tensor::matrix(rows, cols, out)
    }

    /// [`Normalizer::transform`] for a single feature row.
    pub fn transform_row(&self, features: &[f32]) -> Result<Tensor> {
        self.transform(&Tensor::row(features.to_vec())?)
    }

    /// Normalise a single target value for regression.
    pub fn normalise_target(&self, v: f32) -> f32 {
        let c = self.means.len() - 1; // last entry is target stats
        (v - self.means[c]) / self.stds[c]
    }

    /// Denormalise a predicted value back to the original scale.
    pub fn denormalise_target(&self, v: f32) -> f32 {
        let c = self.means.len() - 1;
        v * self.stds[c] + self.means[c]
    }

    /// Serialises as `mean,std` pairs joined by `;`.
    pub fn encode(&self) -> String {
        self.means
            .iter()
            .zip(&self.stds)
            .map(|(m, s)| format!("{m:.8},{s:.8}"))
            .collect::<Vec<_>>()
            .join(";")
    }
    /// Parses the [`Normalizer::encode`] format; errors on a malformed pair.
    pub fn decode(s: &str) -> Result<Self> {
        let mut means = Vec::new();
        let mut stds = Vec::new();
        for token in s.split(';') {
            let p: Vec<&str> = token.split(',').collect();
            if p.len() != 2 {
                return Err(InferError::Format(format!("bad token: {token}")));
            }
            means.push(
                p[0].parse::<f32>()
                    .map_err(|e| InferError::ParseError(e.to_string()))?,
            );
            stds.push(
                p[1].parse::<f32>()
                    .map_err(|e| InferError::ParseError(e.to_string()))?,
            );
        }
        Ok(Self { means, stds })
    }
}
