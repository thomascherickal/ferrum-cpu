use super::*;

impl GenerativeSLM {
    /// Sum log p(ids[i] | ids[..i]) for `i in from..ids.len()` (`from >= 1`).
    ///
    /// Transformer models: the targets are covered by windows of `context_len`
    /// tokens. The first window starts at 0; each later window starts
    /// `context_len / 2` tokens before its first new target, so every target is
    /// scored exactly once with at least half a window of history. Windows are
    /// right-padded with id 0 (safe under the causal mask) and batched
    /// [`SCORE_BATCH`] at a time through one forward pass. Models without
    /// transformer blocks fall back to one forward per target.
    pub(super) fn token_logprobs(&self, ids: &[usize], from: usize) -> Result<Score> {
        let from = from.max(1);
        let mut score = Score {
            logprob: 0.0,
            n_tokens: 0,
            greedy: true,
        };
        if from >= ids.len() {
            return Ok(score);
        }
        let t = self.meta.input_dim;
        let half = (t / 2).max(1);

        // (window start, first target, end target exclusive)
        let mut windows: Vec<(usize, usize, usize)> = Vec::new();
        let mut next = from;
        while next < ids.len() {
            let start = if next <= t { 0 } else { next - half };
            let end = (start + t + 1).min(ids.len());
            windows.push((start, next, end));
            next = end;
        }

        let transformer = CachedTransformer::try_new(&self.model).is_some();
        let mut add = |row: &[f32], target: usize| {
            let p = crate::loss::clamp_prob(row[target]) as f64;
            let argmax = argmax_first(row);
            score.logprob += p.ln();
            score.n_tokens += 1;
            score.greedy &= argmax == target;
        };

        if transformer {
            for chunk in windows.chunks(SCORE_BATCH) {
                let mut input = Vec::with_capacity(chunk.len() * t);
                for &(start, _, _) in chunk {
                    let w = &ids[start..(start + t).min(ids.len())];
                    input.extend(w.iter().map(|&x| x as f32));
                    input.resize(input.len() + (t - w.len()), 0.0);
                }
                let out = self
                    .model
                    .forward(&Tensor::matrix(chunk.len(), t, input)?)?;
                let v = out.matrix_dims()?.1;
                for (b, &(start, first, end)) in chunk.iter().enumerate() {
                    for (target, &id) in ids.iter().enumerate().take(end).skip(first) {
                        let r = b * t + (target - 1 - start);
                        add(&out.data[r * v..(r + 1) * v], id);
                    }
                }
            }
        } else {
            for target in from..ids.len() {
                let start = target.saturating_sub(t);
                let mut ctx: Vec<f32> = vec![0.0; t - (target - start)];
                ctx.extend(ids[start..target].iter().map(|&x| x as f32));
                let out = self.model.forward(&Tensor::matrix(1, t, ctx)?)?;
                let (rows, v) = out.matrix_dims()?;
                add(&out.data[(rows - 1) * v..rows * v], ids[target]);
            }
        }
        Ok(score)
    }

    #[cfg(test)]
    pub(super) fn score_rolling_prefix_for_test(&self, ids: &[usize]) -> f64 {
        self.token_logprobs(ids, 1).unwrap().logprob
    }
}

/// Turn an accumulated negative-log-likelihood sum into an [`Evaluation`]
/// (`count` must be non-zero).
pub(super) fn finish_evaluation(total_nll: f64, count: usize) -> Evaluation {
    let ce = (total_nll / count as f64) as f32;
    Evaluation {
        num_predictions: count,
        cross_entropy: ce,
        bits_per_token: ce / std::f32::consts::LN_2,
        perplexity: ce.exp(),
    }
}
