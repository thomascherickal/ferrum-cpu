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
