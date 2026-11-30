use super::*;

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            context_len: 16,
            embed_dim: 32,
            num_heads: 4,
            num_blocks: 2,
            hidden_dim: 64,
            epochs: 100,
            lr: 0.01,
            batch_size: 16,
            vocab_size: 512,
            weight_decay: 0.0,
            dropout: 0.0,
            window_stride: 0,
            max_tokens: 0,
            qat: true,
            grad_clip: 0.0,
            cosine_lr: false,
            warmup_steps: 0,
            weight_tying: false,
            tokenizer_path: String::new(),
            checkpoint_path: String::new(),
            checkpoint_every: 0,
            resume: false,
            log_every_steps: 0,
            metrics_csv: String::new(),
            stop: StopCondition::default(),
            skip_memory_check: false,
            corpus_id: None,
        }
    }
}

/// Validation-aware training controls (T5): an internal held-out split, early
/// stopping on validation perplexity, and best-epoch checkpointing.
#[derive(Clone, Debug)]
pub struct ValidationConfig {
    /// Fraction of the corpus (in `0.0..1.0`) held out at the **tail** for
    /// validation. The tokenizer/vocabulary is fit on the training portion only.
    pub val_fraction: f32,
    /// Early stopping: stop once validation cross-entropy fails to improve for
    /// this many consecutive epochs. `0` disables early stopping (all epochs run)
    /// but the best-by-validation checkpoint is still returned.
    pub patience: usize,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            val_fraction: 0.1,
            patience: 0,
        }
    }
}

/// Per-epoch report from validation-aware training (T5).
#[derive(Clone, Debug)]
pub struct ValidationProgress {
    /// The epoch this report is for.
    pub epoch: usize,
    /// Training loss for the epoch.
    pub train_loss: f32,
    /// Held-out evaluation for this epoch.
    pub val: Evaluation,
    /// Whether this epoch set a new best validation cross-entropy (and is the
    /// checkpoint that would be returned if training stopped now).
    pub is_best: bool,
}
