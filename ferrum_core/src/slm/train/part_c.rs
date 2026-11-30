use super::*;

impl GenerativeSLM {
    /// Train a transformer SLM with an internal validation split, early stopping
    /// on validation perplexity, and best-epoch checkpointing (T5).
    ///
    /// The corpus is split by character count: the final `val.val_fraction` is
    /// held out for validation and the rest is used for training (the
    /// tokenizer/vocabulary is fit on the training portion only, as it must be).
    /// After every epoch the in-progress model is scored on the held-out text
    /// with [`GenerativeSLM::evaluate`]; the weights with the **lowest validation
    /// cross-entropy** are retained and returned — not necessarily the final
    /// epoch's. When `val.patience > 0`, training stops early once validation
    /// fails to improve for that many consecutive epochs.
    ///
    /// `threads` follows the same convention as
    /// [`GenerativeSLM::train_transformer_config_threaded`] (`0` = auto, `1` =
    /// serial). The callback receives a [`ValidationProgress`] each epoch.
    pub fn train_transformer_config_validated<F>(
        corpus: &str,
        cfg: &TransformerConfig,
        threads: usize,
        val: &ValidationConfig,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(&ValidationProgress),
    {
        Self::train_validated_dyn(corpus, cfg, threads, val, rng, &mut progress_callback)
    }
}
