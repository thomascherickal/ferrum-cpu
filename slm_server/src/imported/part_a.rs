use super::*;

/// Largest scoring window, in tokens: what `eval-gguf` uses, and it bounds the
/// `window x vocab` f32 logits one forward pass holds.
pub(crate) const MAX_SCORE_WINDOW: usize = 512;

/// The scoring window of a model with context `ctx_len`.
pub(super) fn score_window(ctx_len: usize) -> usize {
    ctx_len.min(MAX_SCORE_WINDOW)
}

/// Cut `ids` (the first `n_bos` of which are the BOS prefix) from the left so that the prompt
/// and `max_new` generated tokens fit the `ctx`-token window: the BOS and the most recent
/// tokens are kept, and nothing is ever refused for length. A `max_new` of a whole window or
/// more cannot be honoured (this model has no sliding window); the prompt then keeps the whole
/// window less one slot, as the Ferrum path keeps a full window, and the generation ends where
/// the window does.
pub(super) fn truncate_prompt(
    mut ids: Vec<usize>,
    n_bos: usize,
    ctx: usize,
    max_new: usize,
) -> Vec<usize> {
    let last = ctx.saturating_sub(1).max(1);
    let budget = if max_new >= ctx {
        last
    } else {
        (ctx - max_new).clamp(1, last)
    };
    let keep = budget.saturating_sub(n_bos).max(1);
    if ids.len() > n_bos + keep {
        ids.drain(n_bos..ids.len() - keep);
    }
    ids
}

pub(crate) struct Imported {
    pub(crate) model: LlamaModel,
    pub(crate) tok: GgufTokenizer,
    /// The chat template `run-gguf` would use (`chat_format::detect`), if the file has one.
    pub(crate) chat: Option<ChatFormat>,
}

/// Output of [`Imported::generate`]: the continuation (stop string excluded) and the tokens
/// generated (the one that completed a stop string included, EOS excluded), as on the Ferrum
/// path.
#[derive(Debug, PartialEq)]
pub(crate) struct Generated {
    pub(crate) text: String,
    pub(crate) n_tokens: usize,
}
