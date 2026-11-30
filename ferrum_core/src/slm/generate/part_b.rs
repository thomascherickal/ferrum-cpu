use super::*;

impl GenerativeSLM {
    /// Autoregressively generate next-character sequence completions from a seed text.
    ///
    /// For BPE models (`meta.tokenizer_state` non-empty) generation runs over
    /// subword tokens but `num_chars` still counts **characters**: the output is
    /// `seed` followed by exactly `num_chars` newly generated characters
    /// (fewer only if generation is cut short). Character-level models keep the
    /// original per-character behaviour.
    pub fn generate(
        &self,
        seed: &str,
        num_chars: usize,
        temp: f32,
        rng: &mut Rng,
    ) -> Result<String> {
        // The full-string API is the streaming API with a no-op sink.
        self.generate_stream(seed, num_chars, temp, rng, |_| {})
    }

    /// Like [`GenerativeSLM::generate`] but with full decoding control (I2):
    /// temperature plus top-k, top-p (nucleus), and repetition penalty. See
    /// [`SamplingParams`].
    pub fn generate_with(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<String> {
        self.generate_stream_with(seed, num_chars, params, rng, |_| {})
    }

    /// Streaming counterpart of [`GenerativeSLM::generate`]: identical sampling
    /// and identical return value, but `on_text` is invoked with each newly
    /// generated **fragment** as soon as it is produced, so callers can print a
    /// completion token-by-token (a REPL, a server's SSE stream, a TUI) instead
    /// of waiting for the whole result.
    ///
    /// Guarantees:
    /// - Concatenating every fragment passed to `on_text` yields exactly the
    ///   generated continuation — i.e. the return value with the `seed` prefix
    ///   removed (equivalently, [`GenerativeSLM::generate_continuation`]'s
    ///   output).
    /// - The seed itself is never emitted.
    /// - For a fixed RNG the output and the fragment sequence are deterministic,
    ///   and the returned `String` equals what [`GenerativeSLM::generate`] would
    ///   return for the same arguments.
    ///
    /// Character-level models emit one character per step. BPE models emit
    /// decoded text as whole tokens land, holding back a partial trailing
    /// multi-byte character until it completes (so no `U+FFFD` placeholder is
    /// ever streamed and then revised).
    pub fn generate_stream<F>(
        &self,
        seed: &str,
        num_chars: usize,
        temp: f32,
        rng: &mut Rng,
        on_text: F,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        self.generate_stream_with(
            seed,
            num_chars,
            &SamplingParams::with_temperature(temp),
            rng,
            on_text,
        )
    }

    /// Streaming generation with full decoding control (I2) — the implementation
    /// behind [`GenerativeSLM::generate_stream`] (which passes a
    /// temperature-only [`SamplingParams`]). See [`SamplingParams`] for the
    /// top-k / top-p / repetition-penalty knobs.
    pub fn generate_stream_with<F>(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        rng: &mut Rng,
        mut on_text: F,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        self.generate_stream_core(seed, num_chars, params, None, rng, &mut on_text)
    }
}
