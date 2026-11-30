use super::*;

/// Unified Causal Small Language Model (SLM) for off-grid edge generative AI.
pub struct GenerativeSLM {
    /// The trained network.
    pub model: Sequential,
    /// The input normalizer fitted at training time.
    pub norm: Normalizer,
    /// Task type, tokenizer state and other model metadata.
    pub meta: ModelMetadata,
    /// The BPE tokenizer parsed from `meta.tokenizer_state`, built once.
    pub(super) tokenizer: TokenizerCache,
}

/// One-slot cache of the parsed tokenizer, keyed by the state string it was
/// built from, so a caller that edits the public `meta.tokenizer_state` can
/// never read a stale tokenizer. Errors are not cached.
#[derive(Default)]
pub(super) struct TokenizerCache(pub(super) Mutex<Option<(String, Arc<ByteBpeTokenizer>)>>);
