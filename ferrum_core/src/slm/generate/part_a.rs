/// Why [`GenerativeSLM::generate_tokens`](super::GenerativeSLM::generate_tokens) stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// `max_tokens` tokens were generated, or the run was cancelled through
    /// [`SamplingParams::cancel`](super::SamplingParams::cancel) (then [`Generation::cancelled`] is `true`).
    MaxTokens,
    /// A stop string appeared (it is excluded from the text).
    Stop,
    /// The model emitted the EOS token.
    Eos,
}

/// Output of [`GenerativeSLM::generate_tokens`](super::GenerativeSLM::generate_tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    /// The continuation only (prompt excluded, stop string excluded).
    pub text: String,
    /// Tokens generated (including the one that completed a stop string; EOS
    /// itself is not counted).
    pub n_tokens: usize,
    /// Why generation ended.
    pub stop_reason: StopReason,
    /// The `cancel` flag of [`SamplingParams`](super::SamplingParams) ended the generation: `text` is
    /// what was produced (and streamed) before it, and `stop_reason` is
    /// [`StopReason::MaxTokens`].
    pub cancelled: bool,
}
