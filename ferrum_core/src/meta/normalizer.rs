//! The per-column z-score normalizer and its fitting.
use crate::error::{InferError, Result};
use crate::tensor::Tensor;
use crate::verbose;

// ─────────────────────────────────────────────────────────────────────────────
// Normalizer
// ─────────────────────────────────────────────────────────────────────────────

/// Per-column z-score normalizer (mean and standard deviation per column).
/// For regression the last entry holds the target's statistics.
#[derive(Clone, Debug)]
pub struct Normalizer {
    /// Per-column means.
    pub means: Vec<f32>,
    /// Per-column standard deviations (a std below 1e-8 is stored as 1.0).
    pub stds: Vec<f32>,
}

impl Normalizer {
    /// Computes per-column mean and (population) std of a matrix; errors on 0 rows.
    pub fn fit(x: &Tensor) -> Result<Self> {
        let (rows, cols) = x.matrix_dims()?;
        vprintln!(
            "[csv::Normalizer::fit] Fitting on [{},{}] matrix",
            rows,
            cols
        );
        if rows == 0 {
            return Err(InferError::Format("cannot fit on 0 rows".into()));
        }
        let n = rows as f32;
        let mut means = vec![0.0f32; cols];
        for r in 0..rows {
            #[allow(clippy::needless_range_loop)]
            for c in 0..cols {
                means[c] += x.at(r, c);
            }
        }
        for m in &mut means {
            *m /= n;
        }
        let mut stds = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                stds[c] += (x.at(r, c) - means[c]).powi(2);
            }
        }
        for s in &mut stds {
            *s = (*s / n).sqrt();
            if *s < 1e-8 {
                *s = 1.0;
            }
        }
        vprintln!("[csv::Normalizer::fit] Computed {} column stats", cols);
        if verbose::is_verbose() {
            for c in 0..cols.min(8) {
                vprintln!(
                    "[csv::Normalizer::fit]   col[{}]: mean={:.6}, std={:.6}",
                    c,
                    means[c],
                    stds[c]
                );
            }
            if cols > 8 {
                vprintln!("[csv::Normalizer::fit]   ... ({} more columns)", cols - 8);
            }
        }
        Ok(Self { means, stds })
    }
}
