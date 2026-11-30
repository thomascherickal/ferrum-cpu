use super::*;

/// What a training checkpoint records about the net: its architecture and progress.
/// (Not the corpus, learning rate or seed: a checkpoint stores none of those.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointInfo {
    /// Vocabulary size.
    pub vocab: usize,
    /// Context length.
    pub context: usize,
    /// Embedding width.
    pub embed: usize,
    /// Number of attention heads.
    pub heads: usize,
    /// FFN hidden width.
    pub hidden: usize,
    /// Number of Transformer blocks.
    pub blocks: usize,
    /// Optimizer steps applied so far.
    pub step: u64,
}

impl RunSettings {
    pub(crate) fn of(cfg: &crate::slm::TransformerConfig) -> Self {
        Self {
            batch: cfg.batch_size.max(1) as u64,
            stride: if cfg.window_stride == 0 {
                cfg.context_len
            } else {
                cfg.window_stride
            } as u64,
            lr: cfg.lr,
            cosine: cfg.cosine_lr,
            warmup: cfg.warmup_steps,
            clip: cfg.grad_clip,
            weight_decay: cfg.weight_decay,
            dropout: cfg.dropout,
        }
    }
}
