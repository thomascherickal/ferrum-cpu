use super::*;

/// A trainable decoder-only causal Transformer:
/// `Embedding → [TransformerBlock × N] → LayerNorm → Linear(vocab)`.
///
/// Train with `forward` / `backward` / `step` (Adam), then `to_inference()`
/// to obtain a `Sequential` that serializes to GGUF and runs anywhere
/// (including WASM with KV-cached generation).
///
/// `Clone` produces a deep copy of every weight, gradient, and Adam moment
/// buffer; [`train_transformer_epoch_threaded`] uses it to give each worker
/// thread an independent network to accumulate gradients into.
#[derive(Clone)]
pub struct TransformerNet {
    pub(super) vocab_size: usize,
    pub(super) context_len: usize,
    pub(super) embed_dim: usize,
    pub(super) num_heads: usize,
    pub(super) tok_emb: Param, // [vocab, C]
    pub(super) pos_emb: Param, // [T, C]
    pub(super) blocks: Vec<BlockT>,
    pub(super) lnf_g: Param,
    pub(super) lnf_b: Param,
    pub(super) head_w: Param, // [C, vocab]
    pub(super) step_t: u64,
    /// Quantization Aware Training (int8 QAT simulating GGUF Q8_0): when
    /// enabled, `train_transformer_epoch` runs forward/backward against
    /// Q8_0-snapped weights while Adam updates
    /// full-precision master weights (straight-through estimator).
    pub(super) qat: bool,
    /// Global-norm gradient clipping threshold. When `Some(max_norm)`, every
    /// training step rescales the gradients so their global L2 norm is at most
    /// `max_norm` before the Adam update, preventing divergence at higher
    /// learning rates / larger models. `None` (default) leaves gradients
    /// untouched, so the optimizer step is bit-identical to before.
    pub(super) grad_clip: Option<f32>,
    /// Optional learning-rate schedule (warmup + decay). When `Some`, each
    /// [`TransformerNet::step`] overrides the Adam learning rate with
    /// `schedule.lr_at(step_t)`; `None` (default) uses the optimizer's fixed
    /// `lr`, so the step is unchanged.
    pub(super) lr_schedule: Option<crate::optim::LrSchedule>,
    /// Weight tying (T9): when `true`, the LM head weight is kept equal to the
    /// transpose of the token-embedding table (`head_w = tok_embᵀ`) and their
    /// gradients are summed into the shared parameter, saving `vocab × embed`
    /// independent parameters. `false` (default) trains them independently.
    pub(super) tie_weights: bool,
    /// Decoupled (AdamW) weight-decay coefficient applied to weight matrices
    /// each step (T7). `0.0` (default) disables it. Folded into the Adam used by
    /// [`TransformerNet::step`].
    pub(super) weight_decay: f32,
    /// FFN-hidden dropout probability used during training forward passes (T7).
    /// `0.0` (default) disables it; inference is always dropout-free.
    pub(super) dropout: f32,
    /// Distance in tokens between consecutive training-window starts. `1`
    /// (default) is the legacy fully-overlapping sliding window, where one epoch
    /// trains on every token about `context_len` times; `context_len` gives
    /// non-overlapping windows, so one epoch sees each token once.
    pub(super) window_stride: usize,
    /// Opt-in per-step metrics (see [`StepMetrics`]); no effect on training.
    pub(super) metrics: step_metrics::MetricsState,
    /// Where the current epoch of a config-driven run began, so a checkpoint written inside
    /// it can replay the rest of its window order. `None` outside that loop.
    pub(crate) epoch_start: Option<checkpoint::EpochStart>,
    /// Identity of the corpus the run trains on (`ferrum.ckpt.corpus_id`), if the caller gave one.
    pub(crate) corpus_id: Option<String>,
    /// The batch, stride and learning-rate settings of the run (`ferrum.ckpt.batch_size` etc.),
    /// set by the config-driven trainer; `None` for a checkpoint older than the keys.
    pub(crate) run_settings: Option<checkpoint::RunSettings>,
}
