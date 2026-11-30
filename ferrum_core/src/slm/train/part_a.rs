use super::*;

impl GenerativeSLM {
    /// Train a true decoder-only causal Transformer SLM on a raw text corpus.
    ///
    /// Unlike the flat one-hot MLP, this trains
    /// token + positional embeddings, `num_blocks` causal multi-head attention
    /// blocks, and an LM head end-to-end with Adam, using next-token loss at
    /// every position. The exported model serializes to Ferrum GGUF and runs in
    /// WASM via `TransformerSLMModel` (including KV-cached generation).
    ///
    /// `vocab_size` selects the tokenizer: `0` is character-level (the corpus's
    /// sorted character set), and any value `>= 256` trains a byte-level BPE
    /// tokenizer of that size whose merge list is stored inside the model.
    #[allow(clippy::too_many_arguments)]
    pub fn train_transformer(
        corpus: &str,
        context_len: usize,
        embed_dim: usize,
        num_heads: usize,
        num_blocks: usize,
        hidden_dim: usize,
        epochs: usize,
        lr: f32,
        batch_size: usize,
        vocab_size: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::train_transformer_with_callback(
            corpus,
            context_len,
            embed_dim,
            num_heads,
            num_blocks,
            hidden_dim,
            epochs,
            lr,
            batch_size,
            vocab_size,
            rng,
            |_, _| {},
        )
    }

    /// [`GenerativeSLM::train_transformer`] with an `(epoch, loss)` callback.
    #[allow(clippy::too_many_arguments)]
    pub fn train_transformer_with_callback<F>(
        corpus: &str,
        context_len: usize,
        embed_dim: usize,
        num_heads: usize,
        num_blocks: usize,
        hidden_dim: usize,
        epochs: usize,
        lr: f32,
        batch_size: usize,
        vocab_size: usize,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        // `threads = 1` is the serial path, bit-for-bit identical to before.
        let cfg = legacy_config(
            context_len,
            embed_dim,
            num_heads,
            num_blocks,
            hidden_dim,
            epochs,
            lr,
            batch_size,
            vocab_size,
        );
        Self::train_transformer_inner(corpus, &cfg, 1, rng, &mut progress_callback)
    }
}
