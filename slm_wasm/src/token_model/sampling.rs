use super::*;

impl TokenModel {
    /// Temperature-scaled draw from `probs`; `random_value` in `[0, 1]`. Empty input gives 0.
    pub(crate) fn sample_from_probs(
        &self,
        probs: &[f32],
        temperature: f32,
        random_value: f32,
    ) -> usize {
        if probs.is_empty() {
            return 0;
        }
        let t = if temperature.is_finite() {
            temperature.max(0.01)
        } else {
            1.0
        };
        let lp = |p: f32| {
            if p > 0.0 && p.is_finite() {
                p.ln()
            } else {
                f32::NEG_INFINITY
            }
        };
        let max_lp = probs
            .iter()
            .map(|&p| lp(p))
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_lp.is_finite() {
            return 0;
        }
        let scaled: Vec<f32> = probs
            .iter()
            .map(|&p| ((lp(p) - max_lp) / t).exp())
            .collect();
        let sum: f32 = scaled.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return 0;
        }
        let r = if random_value.is_finite() {
            random_value.clamp(0.0, 1.0 - 1e-7)
        } else {
            0.0
        };
        let mut cumsum = 0.0f32;
        for (i, &v) in scaled.iter().enumerate() {
            cumsum += v / sum;
            if r < cumsum {
                return i;
            }
        }
        scaled.len().saturating_sub(1)
    }

    /// Shannon entropy (0 = certain, ln(V) = uniform).
    pub(crate) fn entropy(&self, probs: &[f32]) -> f32 {
        probs
            .iter()
            .filter(|&&p| p > 1e-10)
            .map(|&p| -p * p.ln())
            .sum()
    }

    /// The top-k token indices, most probable first.
    pub(crate) fn top_k_indices(&self, probs: &[f32], k: usize) -> Vec<usize> {
        let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.iter().take(k).map(|&(i, _)| i).collect()
    }
}
