use super::*;

pub(crate) struct TokenModel {
    pub(super) model: Sequential,
    pub(super) meta_json: String,
    pub(super) vocab_size: usize,
    pub(super) context_len: usize,
    pub(super) num_heads: usize,
    pub(super) num_blocks: usize,
    /// One KV cache per TransformerBlock, in layer order.
    pub(super) caches: Vec<KvCache>,
    /// Sequence position of the next token fed to the cached path.
    pub(super) cache_pos: usize,
}

impl TokenModel {
    pub(crate) fn metadata(&self) -> String {
        self.meta_json.clone()
    }

    pub(crate) fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(crate) fn context_len(&self) -> usize {
        self.context_len
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.num_blocks
    }
}
