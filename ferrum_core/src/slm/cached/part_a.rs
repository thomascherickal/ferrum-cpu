use super::*;

/// Incremental, KV-cached driver over an inference `Sequential` whose layers are
/// `Embedding → TransformerBlock × N → LayerNorm → Linear → Softmax`.
///
/// Feeding tokens one at a time with a per-block [`KvCache`] makes each new-token
/// step O(context) instead of the O(context²) of re-running a full forward over
/// the whole window every token (which `generate` did before). This mirrors the
/// WASM `TransformerSLMModel` path so native (CLI/GUI) generation runs on the
/// same fast inference engine as the browser build.
///
/// [`CachedTransformer::try_new`] returns `None` for models without
/// `TransformerBlock`s (e.g. the embedded-MLP family), so callers transparently
/// fall back to the full-forward loop.
pub(in super::super) struct CachedTransformer<'a> {
    pub(super) model: &'a Sequential,
    /// One cache per `TransformerBlock`, in layer order.
    pub(super) caches: Vec<KvCache>,
    /// Absolute sequence position of the next token to be fed.
    pub(super) pos: usize,
    /// Block context length = cache capacity = positional-table size.
    pub(super) capacity: usize,
}

/// The owned half of a [`CachedTransformer`] (KV caches and position), kept between steps by a
/// resumable generation so it need not borrow the model across calls.
pub(in super::super) struct CacheParts {
    pub(super) caches: Vec<KvCache>,
    pub(super) pos: usize,
    pub(super) capacity: usize,
}

#[cfg(test)]
thread_local! {
    /// Test-only count of `CachedTransformer::feed` calls on this thread.
    pub(in super::super) static FEEDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
