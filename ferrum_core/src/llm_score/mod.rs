//! Rolling log-likelihood of a token sequence under an imported Llama/Qwen model
//! ([`LlamaModel::score_rolling`]); the counterpart of `GenerativeSLM::score_rolling`.
use crate::error::{InferError, Result};
use crate::llm::LlamaModel;
use crate::slm::argmax_first;

/// Log-likelihood of a token sequence ([`LlamaModel::score_rolling`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaScore {
    /// Sum of natural-log probabilities of the scored tokens.
    pub logprob: f64,
    /// Tokens scored: every token but the first.
    pub n_tokens: usize,
}

/// `(start, first target, end target exclusive)` windows covering targets `from..n`. A window feeds
/// `ids[start..min(start + window, n)]` and scores the predictions for `first..end`. The first
/// window starts at 0; each later one starts `window / 2` tokens before its first new target, so
/// every target is scored once with at least `window / 2` tokens of history.
/// Targets before `from` are not scored (they are the conditioning prefix).
fn plan_windows(n: usize, window: usize, from: usize) -> Vec<(usize, usize, usize)> {
    let half = (window / 2).max(1);
    let mut out = Vec::new();
    let mut next = from.max(1);
    while next < n {
        let start = if next <= window { 0 } else { next - half };
        let end = (start + window + 1).min(n);
        out.push((start, next, end));
        next = end;
    }
    out
}

/// `ln softmax(logits)[target]`, computed in f64 so large vocabularies stay accurate.
fn log_prob(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    logits[target] as f64 - max - sum.ln()
}

impl LlamaModel {
    fn check_window(&self, window: usize) -> Result<()> {
        if window < 2 || window > self.cfg.context_len {
            return Err(InferError::DimMismatch(format!(
                "window must be between 2 and the model's context length {} (got {window})",
                self.cfg.context_len
            )));
        }
        Ok(())
    }

    /// Score `ids` with sliding windows of `window` tokens (at most the model's context
    /// length). Every token except the first is scored; to score the first one too, put the
    /// model's BOS token in front, as the tokenizer's `prefix_bos` does for generation.
    ///
    /// Window semantics (identical to `GenerativeSLM::score_rolling`): the first window starts at
    /// token 0; every later window starts `window / 2` tokens before its first unscored token,
    /// so each token is scored exactly once, with at least `window / 2` tokens of history (the
    /// whole prefix while it fits). A text that fits one window is a single forward pass. Unlike
    /// the native scorer there is no probability floor: the log-softmax is exact.
    pub fn score_rolling(&self, ids: &[usize], window: usize) -> Result<LlamaScore> {
        self.check_window(window)?;
        if ids.len() < 2 {
            return Err(InferError::DimMismatch(
                "scoring needs at least two tokens (one to condition on, one to predict)".into(),
            ));
        }
        self.score_from(ids, 1, window).map(|(score, _)| score)
    }

    /// Score `ids[from..]` given everything before it (a loglikelihood of a continuation),
    /// with the windows of [`LlamaModel::score_rolling`] (which is `score_from(ids, 1, ..)`),
    /// and say whether every scored token was the model's argmax (the first one on ties).
    /// Nothing to score (`from >= ids.len()`) is a zero score; `from` 0 counts as 1, since
    /// the first token has nothing to condition on.
    pub fn score_from(
        &self,
        ids: &[usize],
        from: usize,
        window: usize,
    ) -> Result<(LlamaScore, bool)> {
        self.check_window(window)?;
        let (mut logprob, mut n_tokens, mut greedy) = (0.0, 0, true);
        for (start, first, end) in plan_windows(ids.len(), window, from) {
            let input = &ids[start..(start + window).min(ids.len())];
            let logits = self.forward_tokens(input)?;
            let v = self.cfg.vocab_size;
            for (target, &id) in ids.iter().enumerate().take(end).skip(first) {
                let row = &logits.data[(target - 1 - start) * v..(target - start) * v];
                logprob += log_prob(row, id);
                n_tokens += 1;
                greedy &= argmax_first(row) == id;
            }
        }
        Ok((LlamaScore { logprob, n_tokens }, greedy))
    }
}

#[cfg(test)]
mod tests;
