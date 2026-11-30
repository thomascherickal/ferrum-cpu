use super::*;

impl GenerativeSLM {
    /// Score the model's next-token predictions against held-out `text`,
    /// returning cross-entropy, bits-per-token, and perplexity.
    ///
    /// Every token is scored (the first conditioned on
    /// [`GenerativeSLM::bos_id`]); long texts use sliding windows with at least
    /// `context_len / 2` tokens of history (see [`GenerativeSLM::score_rolling`]).
    /// The trained (quantization-aware) weights are used, so the reported
    /// perplexity is the quality of the model you will ship. Character-level
    /// models return an error for characters outside the vocabulary.
    ///
    /// `text` must contain at least one token, else [`InferError::DimMismatch`]
    /// is returned. Use a corpus the model was **not** trained on to measure
    /// generalization.
    pub fn evaluate(&self, text: &str) -> Result<Evaluation> {
        vprintln!(
            "[slm::evaluate] scoring {} chars of held-out text",
            text.chars().count()
        );
        let s = self.score_rolling(text)?;
        if s.n_tokens == 0 {
            return Err(InferError::DimMismatch(
                "evaluation text must contain at least one token".into(),
            ));
        }
        Ok(finish_evaluation(-s.logprob, s.n_tokens))
    }

    /// [`GenerativeSLM::evaluate`] over token ids that are already encoded (a held-out slice of
    /// a token file): every id is scored, the first conditioned on [`GenerativeSLM::bos_id`].
    pub fn evaluate_ids(&self, ids: &[usize]) -> Result<Evaluation> {
        let mut with_bos = vec![self.bos_id()];
        with_bos.extend_from_slice(ids);
        let s = self.token_logprobs(&with_bos, 1)?;
        if s.n_tokens == 0 {
            return Err(InferError::DimMismatch(
                "evaluation text must contain at least one token".into(),
            ));
        }
        Ok(finish_evaluation(-s.logprob, s.n_tokens))
    }

    /// log p(`continuation` | `context`) using the lm-eval-harness convention:
    /// trailing whitespace of `context` moves to the front of `continuation`;
    /// continuation tokens are the suffix of `encode(context + continuation)`
    /// after `encode(context)` (falling back to separate encodes when the joint
    /// encoding does not start with the context's). An empty context is scored
    /// after [`GenerativeSLM::bos_id`].
    pub fn score(&self, context: &str, continuation: &str) -> Result<Score> {
        let trimmed = context.trim_end();
        let (context, continuation) = if trimmed.len() < context.len() {
            (
                trimmed,
                format!("{}{continuation}", &context[trimmed.len()..]),
            )
        } else {
            (context, continuation.to_string())
        };
        if continuation.is_empty() {
            return Ok(Score {
                logprob: 0.0,
                n_tokens: 0,
                greedy: true,
            });
        }
        let ctx_ids = if context.is_empty() {
            vec![self.bos_id()]
        } else {
            self.encode_text(context)?
        };
        let joint = if context.is_empty() {
            None
        } else {
            Some(self.encode_text(&format!("{context}{continuation}"))?)
        };
        let ids = match joint {
            Some(j) if j.len() > ctx_ids.len() && j.starts_with(&ctx_ids) => j,
            _ => {
                let mut ids = ctx_ids.clone();
                ids.extend(self.encode_text(&continuation)?);
                ids
            }
        };
        self.token_logprobs(&ids, ctx_ids.len())
    }

    /// Loglikelihood of all of `text`: every token is scored, the first one
    /// conditioned on [`GenerativeSLM::bos_id`]. Long texts are scored in
    /// sliding windows (see `GenerativeSLM::token_logprobs`).
    pub fn score_rolling(&self, text: &str) -> Result<Score> {
        let mut ids = vec![self.bos_id()];
        ids.extend(self.encode_text(text)?);
        self.token_logprobs(&ids, 1)
    }
}
