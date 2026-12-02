//! The BPE streaming entry point: KV-cached when possible, else full forward.
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::cached::CachedTransformer;
use crate::slm::sampling::SamplingParams;
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;

impl GenerativeSLM {
    /// Streaming BPE generation path. Rebuilds the stored [`ByteBpeTokenizer`],
    /// encodes the seed (document separators become EOS), samples one token at a
    /// time and stops at EOS (the end of the document), at `num_chars`
    /// characters past the seed, or at the `stop` string, whichever comes first.
    /// The result is `seed` verbatim followed by the continuation, so the
    /// character contract matches the char-level path.
    ///
    /// Genuine transformer models drive a per-block [`KvCache`] (the same fast
    /// path as the char-level and WASM builds): one cached `feed` per token and
    /// one re-prime from the newest half window per `context_len / 2` tokens,
    /// with the continuation decoded incrementally, so the cost is linear in
    /// the generated length. Models without transformer blocks (the
    /// embedded-MLP BPE family) fall back to a full forward over the last
    /// `context_len` tokens, left-padded with token 0 when the prompt is shorter
    /// than the window.
    ///
    /// Newly decoded continuation characters are streamed to `on_text` as tokens
    /// land. A trailing partial multi-byte character is held back until it
    /// completes, so a `U+FFFD` placeholder is never emitted and then revised.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_bpe_stream(
        &self,
        tok: &ByteBpeTokenizer,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let context_len = self.meta.input_dim;
        let eos = tok.eos_id();
        let ids = tok.encode_docs(seed);
        vprintln!(
            "[slm::generate_bpe] seed encoded to {} tokens, ctx={}, num_chars={}",
            ids.len(),
            context_len,
            num_chars
        );

        // Bound the loop: every step adds ≥1 byte, but guard against a model
        // that keeps emitting zero-width or repeated control tokens.
        let max_steps = num_chars.saturating_mul(8).saturating_add(64);

        if let Some(cached) = CachedTransformer::try_new(&self.model) {
            return self.generate_bpe_cached(
                tok, seed, &ids, num_chars, params, stop, rng, on_text, cached, eos, max_steps,
            );
        }
        self.generate_bpe_full(
            tok, seed, ids, num_chars, params, stop, rng, on_text, eos, max_steps,
        )
    }
}
