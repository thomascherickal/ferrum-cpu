use super::*;

/// Wraps an f32 [`LlamaModel`] and fine-tunes it by next-token cross-entropy
/// with AdamW. See the module docs for the full feature set.
pub struct LlamaTrainer {
    /// The model being fine-tuned; its weights are updated in place.
    pub model: LlamaModel,
    pub(super) grads: Buffers,
    pub(super) m: Buffers,
    pub(super) v: Buffers,
    pub(super) adam: Adam,
    pub(super) weight_decay: f32,
    pub(super) grad_clip: Option<f32>,
    pub(super) lr_schedule: Option<LrSchedule>,
    pub(super) dropout: f32,
    pub(super) qat: bool,
    pub(super) step_t: u64,
    /// The run recorded in (and checked against) checkpoints; see [`LlamaTrainer::begin_run`].
    pub(super) run: run::RunState,
}
