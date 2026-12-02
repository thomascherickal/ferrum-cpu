//! The per-block key/value cache for token-at-a-time generation.

/// Per-block key/value cache for token-at-a-time generation. Holding the K/V
/// rows of already-processed positions turns each new-token forward pass from
/// O(T²) into O(T).
pub struct KvCache {
    pub(super) k: Vec<f32>, // [len, dim] row-major
    pub(super) v: Vec<f32>,
    pub(super) len: usize,
    pub(super) capacity: usize,
    pub(super) dim: usize,
}

impl KvCache {
    /// `capacity` should be the block's `context_len`; `dim` its embedding dim.
    pub fn new(capacity: usize, dim: usize) -> Self {
        Self {
            k: Vec::with_capacity(capacity * dim),
            v: Vec::with_capacity(capacity * dim),
            len: 0,
            capacity,
            dim,
        }
    }
    /// Number of positions currently cached.
    pub fn len(&self) -> usize {
        self.len
    }
    /// True when no position is cached.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// True when the cache holds `capacity` positions.
    pub fn is_full(&self) -> bool {
        self.len >= self.capacity
    }
    /// Maximum number of positions the cache was sized for.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Drop all cached positions (start a fresh sequence).
    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}
