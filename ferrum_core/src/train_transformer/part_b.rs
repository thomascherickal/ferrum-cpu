use super::*;

impl TransformerNet {
    /// Build a freshly initialised net (GPT-style init, std 0.02, LayerNorm gains 1). Fails with `DimMismatch` if `embed_dim` is not divisible by `num_heads`, any size is zero, or the sizes fail the size check.
    pub fn new(
        vocab_size: usize,
        context_len: usize,
        embed_dim: usize,
        num_heads: usize,
        hidden_dim: usize,
        num_blocks: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if num_heads == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(InferError::DimMismatch(format!(
                "embedding_dim {embed_dim} must be divisible by num_heads {num_heads}"
            )));
        }
        if vocab_size == 0
            || context_len == 0
            || num_blocks == 0
            || embed_dim == 0
            || hidden_dim == 0
        {
            // (A zero embed/hidden width otherwise trained fine, then failed to save.)
            return Err(InferError::DimMismatch(
                "vocab_size, context_len, embed_dim, hidden_dim and num_blocks must be > 0".into(),
            ));
        }
        Self::check_size(vocab_size, context_len, embed_dim, hidden_dim, num_blocks)?;
        let scale = 0.02f32; // GPT-style init
        vprintln!("[train_transformer::TransformerNet::new] vocab={}, ctx={}, dim={}, heads={}, hidden={}, blocks={}",
            vocab_size, context_len, embed_dim, num_heads, hidden_dim, num_blocks);
        Ok(Self {
            vocab_size,
            context_len,
            embed_dim,
            num_heads,
            tok_emb: Param::randn(vec![vocab_size, embed_dim], scale, rng),
            pos_emb: Param::randn(vec![context_len, embed_dim], scale, rng),
            blocks: (0..num_blocks)
                .map(|_| BlockT::new(embed_dim, hidden_dim, scale, rng))
                .collect(),
            lnf_g: Param::constant(vec![embed_dim], 1.0),
            lnf_b: Param::constant(vec![embed_dim], 0.0),
            head_w: Param::randn(vec![embed_dim, vocab_size], scale, rng),
            step_t: 0,
            qat: false,
            grad_clip: None,
            lr_schedule: None,
            tie_weights: false,
            weight_decay: 0.0,
            dropout: 0.0,
            window_stride: 1,
            metrics: Default::default(),
            epoch_start: None,
            corpus_id: None,
            run_settings: None,
        })
    }

    /// Vocabulary size (rows of the token embedding).
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Context length (rows of the positional embedding; the longest window the net sees).
    pub fn context_len(&self) -> usize {
        self.context_len
    }

    /// Enable or disable int8 QAT simulating GGUF Q8_0 (see the `qat`
    /// field docs). Off by default; `GenerativeSLM` turns it on.
    pub fn set_qat(&mut self, enabled: bool) {
        self.qat = enabled;
    }

    /// Whether int8 QAT is enabled.
    pub fn qat_enabled(&self) -> bool {
        self.qat
    }

    /// Set the global-norm gradient-clipping threshold (see the `grad_clip`
    /// field docs). `Some(max_norm)` clips before each step; `None` disables.
    pub fn set_grad_clip(&mut self, max_norm: Option<f32>) {
        self.grad_clip = max_norm;
    }

    /// The global-norm gradient-clipping threshold, or `None` when clipping is off.
    pub fn grad_clip(&self) -> Option<f32> {
        self.grad_clip
    }

    /// Set the learning-rate schedule (warmup + decay). When `Some`, it
    /// overrides the Adam learning rate at every [`TransformerNet::step`] using
    /// the network's internal 1-based step counter; `None` keeps the fixed `lr`.
    pub fn set_lr_schedule(&mut self, schedule: Option<crate::optim::LrSchedule>) {
        self.lr_schedule = schedule;
    }
}
