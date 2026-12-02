//! Helpers shared by the streaming paths: class index, logits, KV window step.
use crate::error::Result;
use crate::slm::cached::CachedTransformer;
use crate::slm::GenerativeSLM;
use crate::tensor::Tensor;
use crate::verbose;
use std::collections::HashMap;

impl GenerativeSLM {
    /// Map each class name (a char's hex) to its index, so per-step token
    /// lookup is O(1) instead of an O(vocab) linear scan per character.
    pub(super) fn class_index(&self) -> HashMap<&str, usize> {
        self.meta
            .class_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect()
    }

    /// Token-ID input `[1, context_len]` to the last row's log-probabilities.
    pub(super) fn last_row_logits(&self, ids: Vec<f32>, context_len: usize) -> Result<Vec<f32>> {
        let input = Tensor::matrix(1, context_len, ids)?;
        let out = self.model.forward(&input)?;
        let (rows, cols) = out.matrix_dims()?;
        // The model ends in Softmax; convert probabilities back to
        // log-space so temperature scaling behaves correctly.
        Ok(out.data[(rows - 1) * cols..]
            .iter()
            .map(|&p| p.max(1e-12).ln())
            .collect())
    }
}

/// Verbose stats of one step's logits.
pub(super) fn trace_logits(step: usize, next_dist: &[f32]) {
    if verbose::is_verbose() {
        let (lmin, lmax, lmean) = verbose::stats(next_dist);
        vprintln!(
            "[slm::generate] Step {}: logits stats: min={:.4}, max={:.4}, mean={:.4}",
            step,
            lmin,
            lmax,
            lmean
        );
    }
}

/// Advance the window by the freshly sampled token. If it would overflow the
/// context, slide and re-prime from the newest half window (one re-prime per
/// cap/2 tokens instead of one per token); otherwise extend the cache
/// incrementally with a single cheap feed. Returns the next distribution.
pub(super) fn advance_window(
    cached: &mut CachedTransformer,
    window: &mut Vec<usize>,
    next_idx: usize,
    cap: usize,
) -> Result<Vec<f32>> {
    window.push(next_idx);
    if window.len() > cap {
        window.drain(..window.len() - (cap / 2).max(1));
        cached.prime(window)
    } else {
        cached.feed(next_idx)
    }
}
