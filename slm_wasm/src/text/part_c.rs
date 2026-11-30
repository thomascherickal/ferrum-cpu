use super::*;

impl TextSlm {
    /// The next piece of text of the generation begun by [`TextSlm::start`], or `None` when it is
    /// over (or none was started). Never an empty string: held-back text (a half character, a
    /// possible stop string) arrives with a later chunk.
    pub fn next_chunk(&mut self) -> Result<Option<String>, String> {
        while let Some((stream, rng)) = self.run.as_mut() {
            let step = self.slm.stream_next(stream, rng);
            self.tokens = stream.n_tokens();
            match step {
                Ok(Some(chunk)) if chunk.is_empty() => {}
                Ok(Some(chunk)) => return Ok(Some(chunk)),
                Ok(None) => self.run = None,
                Err(e) => {
                    self.run = None;
                    return Err(e.to_string());
                }
            }
        }
        Ok(None)
    }

    /// Tokens generated so far by the latest `start` (kept after it ends or is cancelled).
    pub fn tokens_generated(&self) -> usize {
        self.tokens
    }

    /// Abandon the generation in progress; the next `next_chunk` returns `None`.
    pub fn cancel(&mut self) {
        self.run = None;
    }

    /// Rolling log-probability of all of `text` (every token scored, the first one conditioned on
    /// the document separator): what `eval` and `/v1/loglikelihood_rolling` report.
    pub fn score(&self, text: &str) -> Result<f64, String> {
        self.slm
            .score_rolling(text)
            .map(|s| s.logprob)
            .map_err(|e| e.to_string())
    }
}
