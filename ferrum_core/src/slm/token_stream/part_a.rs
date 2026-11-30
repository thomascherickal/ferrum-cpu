use super::*;

/// The state of one generation in progress, made by [`GenerativeSLM::token_stream`] and advanced
/// by [`GenerativeSLM::stream_next`]. It owns everything but the model and the RNG, so it can be
/// kept between calls. Drive it with the model that made it.
pub struct GenStream {
    pub(super) cache: Option<CacheParts>,
    pub(super) bpe: Option<Arc<ByteBpeTokenizer>>,
    pub(super) eos: Option<usize>,
    pub(super) params: SamplingParams,
    pub(super) stops: Vec<String>,
    pub(super) max_stop: usize,
    pub(super) max_tokens: usize,
    pub(super) cap: usize,
    pub(super) keep: usize,
    pub(super) window: Vec<usize>,
    pub(super) dist: Vec<f32>,
    pub(super) text: String,
    pub(super) pending: Vec<u8>,
    pub(super) n_tokens: usize,
    pub(super) emitted: usize,
    pub(super) reason: StopReason,
    pub(super) stopped: bool,
    pub(super) done: bool,
    pub(super) cancelled: bool,
}

impl GenStream {
    /// Tokens generated so far (the one that completed a stop string included, EOS not).
    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    /// True once [`GenerativeSLM::stream_next`] has returned `None`.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The result so far; complete once the stream is done.
    pub fn into_generation(self) -> Generation {
        Generation {
            text: self.text,
            n_tokens: self.n_tokens,
            stop_reason: self.reason,
            cancelled: self.cancelled,
        }
    }
}

impl GenerativeSLM {
    /// Start a generation with the semantics of [`GenerativeSLM::generate_tokens`] (same prompt
    /// handling, stop strings and EOS) without running it: the prompt is encoded and primed, then
    /// [`GenerativeSLM::stream_next`] produces the text.
    pub fn token_stream(
        &self,
        prompt: &str,
        max_tokens: usize,
        stops: &[String],
        params: &SamplingParams,
    ) -> Result<GenStream> {
        self.require_token_id_model()?;
        let bpe = self.bpe()?;
        let eos = bpe.as_ref().and_then(|t| t.eos_id());
        let mut cached = CachedTransformer::try_new(&self.model).ok_or_else(|| {
            InferError::DimMismatch("generate_tokens needs a transformer model".into())
        })?;
        let cap = cached.capacity().max(1);
        let keep = (cap / 2).max(1);

        let mut window = self.encode_text(prompt)?;
        if window.is_empty() {
            window.push(self.bos_id());
        }
        if window.len() > cap {
            window.drain(..window.len() - cap);
        }
        let dist = cached.prime(&window)?;
        Ok(GenStream {
            cache: Some(cached.into_parts()),
            bpe,
            eos,
            params: params.clone(),
            stops: stops.to_vec(),
            max_stop: stops.iter().map(|s| s.len()).max().unwrap_or(0),
            max_tokens,
            cap,
            keep,
            window,
            dist,
            text: String::new(),
            pending: Vec::new(),
            n_tokens: 0,
            emitted: 0,
            reason: StopReason::MaxTokens,
            stopped: false,
            done: false,
            cancelled: false,
        })
    }
}
