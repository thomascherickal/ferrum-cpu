use super::*;

/// Number of base tokens (one per byte value).
pub(super) const BASE_VOCAB: usize = 256;

/// A trained byte-level BPE tokenizer.
///
/// The full state is the ordered merge list: token `256 + i` is defined as
/// the concatenation of merge `i`'s pair, so [`encode_state`](Self::encode_state)
/// serialises merges only and [`from_state`](Self::from_state) rebuilds the
/// vocabulary deterministically.
pub struct ByteBpeTokenizer {
    /// id → byte string. ids 0..256 are the single bytes; special tokens (if
    /// any) occupy the highest ids and map to empty byte strings.
    pub(super) vocab: Vec<Vec<u8>>,
    /// Learned merges in order; merge `i` creates token id `256 + i`.
    pub(super) merges: Vec<(u32, u32)>,
    /// `pair → merge rank` (= index in `merges`), for the O(applied) rank-based
    /// encoder (K1). Rebuilt whenever `merges` changes.
    pub(super) ranks: HashMap<(u32, u32), usize>,
    /// Named special tokens (BOS/EOS/PAD/UNK, …) in id order (K3). Their ids are
    /// reserved **above** the byte + merge range, so adding them never collides
    /// with bytes or merges. They never arise from encoding ordinary text and
    /// decode to the empty string.
    pub(super) special: Vec<String>,
}

/// Conventional names for the four standard special tokens (K3).
/// Name of the beginning-of-sequence special token.
pub const TOK_BOS: &str = "<bos>";

/// Name of the end-of-sequence special token.
pub const TOK_EOS: &str = "<|endoftext|>";

/// Name of the padding special token.
pub const TOK_PAD: &str = "<pad>";

/// Name of the unknown special token.
pub const TOK_UNK: &str = "<unk>";

/// Document separator used by prepared corpora (`train_transformer prepare`)
/// and TinyStories. [`ByteBpeTokenizer::encode_docs`] maps it to the EOS special
/// token, and [`ByteBpeTokenizer::train_with_docs`] keeps it out of the merges.
pub const DOC_SEP: &str = TOK_EOS; // "<|endoftext|>" since Phase 0-G GT

impl ByteBpeTokenizer {
    /// A tokenizer with no merges: pure byte-level (vocab = 256).
    pub fn byte_level() -> Self {
        Self {
            vocab: (0..=255u8).map(|b| vec![b]).collect(),
            merges: Vec::new(),
            ranks: HashMap::new(),
            special: Vec::new(),
        }
    }

    /// Rebuild the `pair → rank` map from the current merge list.
    pub(super) fn rebuild_ranks(&mut self) {
        self.ranks = self
            .merges
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i))
            .collect();
    }

    /// Total number of token ids: base bytes, merges and special tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The raw bytes of one token, if the ID is in range.
    pub fn token_bytes(&self, id: usize) -> Option<&[u8]> {
        self.vocab.get(id).map(Vec::as_slice)
    }
}
