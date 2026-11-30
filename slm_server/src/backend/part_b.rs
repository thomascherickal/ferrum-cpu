use super::*;

impl Backend {
    /// `/v1/loglikelihood`: `{logprob, n_tokens, greedy}`.
    pub(crate) fn score(&self, context: &str, continuation: &str) -> Result<Value> {
        let (logprob, n_tokens, greedy) = match self {
            #[cfg(test)]
            Backend::Stub(_) => (0.0, 0, false),
            Backend::Ferrum(m) => {
                let s = m.score(context, continuation)?;
                (s.logprob, s.n_tokens, s.greedy)
            }
            Backend::Imported(m) => {
                let (s, greedy) = m.score(context, continuation)?;
                (s.logprob, s.n_tokens, greedy)
            }
        };
        Ok(json!({"logprob": logprob, "n_tokens": n_tokens, "greedy": greedy}))
    }

    /// `/v1/loglikelihood_rolling`: `{logprob, n_tokens}`.
    pub(crate) fn score_rolling(&self, text: &str) -> Result<Value> {
        let (logprob, n_tokens) = match self {
            #[cfg(test)]
            Backend::Stub(_) => (0.0, 0),
            Backend::Ferrum(m) => {
                let s = m.score_rolling(text)?;
                (s.logprob, s.n_tokens)
            }
            Backend::Imported(m) => {
                let s = m.score_rolling(text)?;
                (s.logprob, s.n_tokens)
            }
        };
        Ok(json!({"logprob": logprob, "n_tokens": n_tokens}))
    }

    /// `/v1/generate`: `{text, n_tokens}`.
    /// A request whose client already left is skipped (the reply is discarded); one that
    /// disconnects mid-run ends at its next token. Scoring has no such check.
    pub(crate) fn generate(&self, g: &GenRequest) -> Result<Value> {
        if g.cancelled() {
            return Ok(Value::Null);
        }
        let (text, n_tokens) =
            match self {
                #[cfg(test)]
                Backend::Stub(st) => {
                    st.started.fetch_add(1, Ordering::SeqCst);
                    for _ in 0..g.max_tokens.unwrap_or(1) {
                        if g.cancelled() {
                            break;
                        }
                        st.ticks.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    (String::new(), 0)
                }
                Backend::Ferrum(_) if g.chat => return Err(InferError::Format(
                    "chat: a Ferrum model has no chat template; send the prompt without \"chat\""
                        .into(),
                )),
                Backend::Ferrum(m) => {
                    let params = SamplingParams {
                        temperature: g.temperature,
                        top_k: g.top_k,
                        top_p: g.top_p,
                        repetition_penalty: g.repetition_penalty.unwrap_or(1.0),
                        cancel: g.cancel.clone(),
                    };
                    let o = m.generate_tokens(
                        &g.prompt,
                        g.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
                        &g.stop,
                        &params,
                        &mut Rng::new(g.seed),
                    )?;
                    (o.text, o.n_tokens)
                }
                Backend::Imported(m) => {
                    let o = m.generate(g)?;
                    (o.text, o.n_tokens)
                }
            };
        Ok(json!({"text": text, "n_tokens": n_tokens}))
    }
}
