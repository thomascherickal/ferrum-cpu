//! The streaming driver shared by the plain and stop-criterion APIs.
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::cached::CachedTransformer;
use crate::slm::sampling::SamplingParams;
use crate::slm::GenerativeSLM;

impl GenerativeSLM {
    /// Core streaming generation shared by the plain and stop-criterion APIs.
    /// When `stop` is `Some`, generation halts once the stop string appears in
    /// the continuation (I3).
    pub(in super::super) fn generate_stream_core(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<String> {
        vprintln!("[slm::GenerativeSLM::generate_stream] seed=\"{}\", num_chars={}, temp={:.2}, top_k={}, top_p={:.2}, rep={:.2}, stop={:?}",
            seed.chars().take(50).collect::<String>(), num_chars,
            params.temperature, params.top_k, params.top_p, params.repetition_penalty, stop);

        if let Some(tok) = self.bpe()? {
            return self.generate_bpe_stream(&tok, seed, num_chars, params, stop, rng, on_text);
        }

        self.require_token_id_model()?;
        // A seed char outside the vocabulary used to map silently to token 0;
        // name it instead (scoring has always errored the same way). CR stays
        // tolerated, as `encode_text` drops it.
        self.encode_text(seed)?;
        let context_len = self.meta.input_dim;
        vprintln!(
            "[slm::generate] vocab_size={}, context_len={}",
            self.meta.output_dim,
            context_len
        );

        // Fast path: genuine transformer models generate token-at-a-time with a
        // per-block KV cache (O(context) per token). Token-ID models without
        // transformer blocks fall through to the full-forward loop.
        if let Some(cached) = CachedTransformer::try_new(&self.model) {
            return self
                .generate_char_cached_stream(seed, num_chars, params, stop, rng, on_text, cached);
        }

        self.generate_char_full_stream(seed, num_chars, params, stop, rng, on_text)
    }
}
