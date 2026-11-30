use super::*;

// One value per server, built once on the model thread and never moved after that.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Backend {
    Ferrum(GenerativeSLM),
    Imported(Imported),
    /// Test stand-in for a slow model: counts generate starts and ticks.
    #[cfg(test)]
    Stub(Arc<StubStats>),
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct StubStats {
    pub(crate) started: std::sync::atomic::AtomicUsize,
    pub(crate) ticks: std::sync::atomic::AtomicUsize,
}

/// `max_tokens` when a generate request omits it (capped by the server's `--max-tokens`).
pub(crate) const DEFAULT_MAX_TOKENS: usize = 64;

pub(super) fn default_top_p() -> f32 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GenRequest {
    pub(crate) prompt: String,
    /// `None` until the HTTP layer fills in the default, capped by the server limit.
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) stop: Vec<String>,
    #[serde(default)]
    pub(crate) temperature: f32,
    #[serde(default)]
    pub(crate) top_k: usize,
    #[serde(default = "default_top_p")]
    pub(crate) top_p: f32,
    #[serde(default)]
    pub(crate) seed: u64,
    /// `None` until the HTTP layer fills in the server default.
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    /// Wrap the prompt in the imported model's chat template (default: a raw completion).
    /// A Ferrum model has no chat template, so `true` is an error there.
    #[serde(default)]
    pub(crate) chat: bool,
    /// Set by the HTTP layer when the client disconnects; never read from the body.
    #[serde(skip)]
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

impl GenRequest {
    pub(super) fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }
}
