use super::*;

impl Imported {
    /// Completion of `g.prompt`: up to `max_tokens` tokens, stopping at EOS or at the first
    /// stop string (excluded from the text). Raw by default; with `g.chat` the prompt is one
    /// user turn in the file's chat template and the template's end-of-turn token also stops
    /// (both as `run-gguf`), and a file without a recognised template is an error. A prompt
    /// too long for the context window together with `max_tokens` is cut from the left
    /// ([`truncate_prompt`]; for a chat prompt the template's opening tokens go first), and
    /// generation ends when the window is full.
    pub(crate) fn generate(&self, g: &GenRequest) -> Result<Generated> {
        let fmt =
            match (g.chat, self.chat) {
                (false, _) => None,
                (true, Some(f)) => Some(f),
                (true, None) => return Err(InferError::Format(
                    "chat: this model has no chat template Ferrum recognises (ChatML, Llama 3, \
                     Llama 2 [INST], Zephyr); send the prompt without \"chat\""
                        .into(),
                )),
            };
        let mut prompt: Vec<usize> = self.tok.prefix_bos().into_iter().collect();
        let n_bos = prompt.len();
        match fmt {
            Some(f) => prompt.extend(chat_format::encode_segments(
                &self.tok,
                &chat_format::render(f, &g.prompt),
            )),
            None => prompt.extend(self.tok.encode(&g.prompt)),
        }
        let max_new = g.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
        let prompt = truncate_prompt(prompt, n_bos, self.model.cfg.context_len, max_new);
        let params = SamplingParams {
            temperature: g.temperature,
            top_k: g.top_k,
            top_p: g.top_p,
            repetition_penalty: g.repetition_penalty.unwrap_or(1.0),
            ..SamplingParams::default()
        };
        let mut eos: Vec<usize> = self.tok.eos().into_iter().collect();
        if let Some(id) = fmt.and_then(|f| self.tok.token_id(chat_format::stop_token(f))) {
            eos.push(id);
        }
        let anchor = prompt.last().copied().unwrap_or(0);
        let mut matcher = StopMatcher::new(&self.tok, anchor, &g.stop);
        let mut out = self.model.generate_until(
            &prompt,
            max_new,
            &params,
            &eos,
            &mut Rng::new(g.seed),
            &mut |out| {
                if g.cancel.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)) {
                    return true;
                }
                matcher.check(out)
            },
        )?;
        if out.last().is_some_and(|t| eos.contains(t)) {
            out.pop();
        }
        let text = match matcher.cut() {
            Some(cut) => cut.to_string(),
            None => self.continuation_text(anchor, &out),
        };
        Ok(Generated {
            text,
            n_tokens: out.len(),
        })
    }
}
