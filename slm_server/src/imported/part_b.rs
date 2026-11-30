use super::*;

impl Imported {
    /// The backend for `model` and `tok`, read from `g`; the chat format is detected as
    /// `run-gguf` detects it (the template string, else the vocabulary).
    pub(crate) fn new(model: LlamaModel, tok: GgufTokenizer, g: &Gguf) -> Self {
        let chat = chat_format::detect(
            g.meta("tokenizer.chat_template").and_then(|v| v.as_str()),
            g.architecture(),
            |p| tok.token_id(p).is_some(),
        );
        Imported { model, tok, chat }
    }

    /// The BOS token when the file says to prepend one (`add_bos_token` and a BOS id): the
    /// same rule as generation and `eval-gguf`.
    pub(super) fn scoring_prefix(&self) -> Vec<usize> {
        self.tok.prefix_bos().into_iter().collect()
    }

    pub(super) fn score_ids(&self, ids: &[usize], from: usize) -> Result<(LlamaScore, bool)> {
        self.model
            .score_from(ids, from, score_window(self.model.cfg.context_len))
    }

    /// Loglikelihood of `continuation` after `context`, split like `GenerativeSLM::score`:
    /// trailing whitespace of the context moves onto the continuation, and the joint
    /// encoding is used when it extends the context's tokens.
    pub(crate) fn score(&self, context: &str, continuation: &str) -> Result<(LlamaScore, bool)> {
        let trimmed = context.trim_end();
        let (context, continuation) = (
            trimmed,
            format!("{}{continuation}", &context[trimmed.len()..]),
        );
        if continuation.is_empty() {
            return Ok((
                LlamaScore {
                    logprob: 0.0,
                    n_tokens: 0,
                },
                true,
            ));
        }
        let mut ctx_ids = self.scoring_prefix();
        ctx_ids.extend(self.tok.encode(context));
        if ctx_ids.is_empty() {
            return Err(InferError::DimMismatch(
                "context is empty and the model prepends no BOS token".into(),
            ));
        }
        let mut joint = self.scoring_prefix();
        joint.extend(self.tok.encode(&format!("{context}{continuation}")));
        let ids = if joint.len() > ctx_ids.len() && joint.starts_with(&ctx_ids) {
            joint
        } else {
            let mut ids = ctx_ids.clone();
            ids.extend(self.tok.encode(&continuation));
            ids
        };
        self.score_ids(&ids, ctx_ids.len())
    }

    /// Loglikelihood of all of `text`. With a BOS every token is scored; without one (the file
    /// does not prepend any) the first token has nothing to condition on and is not scored.
    /// A context longer than the window needs no cutting: the windows slide so every scored
    /// token keeps at least half a window of the most recent history.
    pub(crate) fn score_rolling(&self, text: &str) -> Result<LlamaScore> {
        let mut ids = self.scoring_prefix();
        ids.extend(self.tok.encode(text));
        self.score_ids(&ids, 1).map(|(s, _)| s)
    }

    /// The text of `out`, generated after the prompt token `anchor`: decoded together with the
    /// anchor so a leading space survives SentencePiece's dummy-prefix stripping.
    pub(super) fn continuation_text(&self, anchor: usize, out: &[usize]) -> String {
        continuation_text(&self.tok, anchor, out)
    }
}
