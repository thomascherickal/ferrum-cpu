use super::*;

impl GenerativeSLM {
    /// [`GenerativeSLM::generate_with`] that **stops early** at a natural
    /// boundary (I3): generation halts as soon as the `stop` string appears in
    /// the generated continuation (and the result ends right after it), or after
    /// `max_chars` characters — whichever comes first. Useful with a sentence
    /// terminator or a document separator (see the tokenizer's special tokens,
    /// K3). An empty `stop` disables early stopping.
    pub fn generate_until(
        &self,
        seed: &str,
        max_chars: usize,
        stop: &str,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<String> {
        self.generate_stream_until(seed, max_chars, stop, params, rng, |_| {})
    }

    /// Streaming counterpart of [`GenerativeSLM::generate_until`] (I3).
    pub fn generate_stream_until<F>(
        &self,
        seed: &str,
        max_chars: usize,
        stop: &str,
        params: &SamplingParams,
        rng: &mut Rng,
        mut on_text: F,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let stop = if stop.is_empty() { None } else { Some(stop) };
        self.generate_stream_core(seed, max_chars, params, stop, rng, &mut on_text)
    }

    /// Generate a completion from `seed` and return **only the newly generated
    /// text**, excluding the seed prefix.
    ///
    /// [`GenerativeSLM::generate`] returns `seed` followed by the continuation
    /// (the natural shape for printing a running document); this is the
    /// ergonomic counterpart for callers that only want the model's own output
    /// — chat replies, autocomplete suggestions, code completion. The character
    /// budget (`num_chars`) and sampling semantics are identical to
    /// [`GenerativeSLM::generate`]; only the returned slice differs.
    pub fn generate_continuation(
        &self,
        seed: &str,
        num_chars: usize,
        temp: f32,
        rng: &mut Rng,
    ) -> Result<String> {
        let full = self.generate(seed, num_chars, temp, rng)?;
        // `generate` always returns the seed verbatim as a prefix, so skipping
        // the seed's character count yields exactly the continuation.
        let seed_chars = seed.chars().count();
        Ok(full.chars().skip(seed_chars).collect())
    }

    /// [`GenerativeSLM::generate_continuation`] with full decoding control (I2):
    /// returns only the newly generated text (seed prefix removed).
    pub fn generate_continuation_with(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<String> {
        let full = self.generate_with(seed, num_chars, params, rng)?;
        let seed_chars = seed.chars().count();
        Ok(full.chars().skip(seed_chars).collect())
    }

    /// Generate up to `max_tokens` tokens after `prompt`, returning only the
    /// continuation. Stops early at the first of `stops` to appear (excluded
    /// from the text) or when the model emits EOS. Any prompt length works: a
    /// prompt longer than the context keeps its most recent tokens; an empty
    /// prompt starts from [`GenerativeSLM::bos_id`].
    ///
    /// When the KV cache fills, it is re-primed from the most recent
    /// `context_len / 2` tokens, so the cost is one re-prime per
    /// `context_len / 2` generated tokens rather than one per token (learned
    /// absolute positions rule out sliding the cache by one).
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_tokens: usize,
        stops: &[String],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<Generation> {
        self.generate_tokens_with(prompt, max_tokens, stops, params, rng, &mut |_| {})
    }
}
