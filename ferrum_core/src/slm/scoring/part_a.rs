/// Result of scoring a trained model against held-out text with
/// [`GenerativeSLM::evaluate`](super::GenerativeSLM::evaluate).
///
/// All three fields describe the model's next-token predictive quality on the
/// supplied text, using exactly the same forward path that generation uses, so
/// the numbers reflect the shipped (quantization-aware) model.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// Number of next-token predictions scored (every token of the text, the
    /// first conditioned on the BOS token).
    pub num_predictions: usize,
    /// Mean next-token negative log-likelihood in **nats** (natural-log
    /// cross-entropy). Lower is better.
    pub cross_entropy: f32,
    /// Mean next-token cross-entropy in **bits** (`cross_entropy / ln 2`).
    pub bits_per_token: f32,
    /// Perplexity, `exp(cross_entropy)`. Lower is better; a uniform model over a
    /// vocabulary of `V` tokens scores `V`.
    pub perplexity: f32,
}

/// Loglikelihood of a token span under the model ([`GenerativeSLM::score`](super::GenerativeSLM::score),
/// [`GenerativeSLM::score_rolling`](super::GenerativeSLM::score_rolling)).
///
/// Per-token probabilities come from the model's softmax output, clamped at
/// `1e-12`, so one token contributes at least `ln(1e-12) ≈ −27.63`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// Sum of natural-log probabilities of the scored tokens.
    pub logprob: f64,
    /// Number of tokens scored.
    pub n_tokens: usize,
    /// True when every scored token was the model's argmax prediction.
    pub greedy: bool,
}

/// Windows scored per batched forward pass in [`GenerativeSLM::token_logprobs`].
pub(super) const SCORE_BATCH: usize = 32;
