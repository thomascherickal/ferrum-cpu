use super::*;

/// Hyperparameters for training a causal transformer SLM.
///
/// Used by `GenerativeSLM::train_transformer_config` and
/// `GenerativeSLM::load_or_train`. `Default` matches the CLI defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    /// Context window in characters.
    pub context_len: usize,
    /// Embedding dimension (must be divisible by `num_heads`).
    pub embed_dim: usize,
    /// Attention heads per block.
    pub num_heads: usize,
    /// Number of transformer blocks.
    pub num_blocks: usize,
    /// FFN hidden width.
    pub hidden_dim: usize,
    /// Training epochs.
    pub epochs: usize,
    /// Adam learning rate.
    pub lr: f32,
    /// Minibatch size (sequences per step).
    pub batch_size: usize,
    /// Byte-level BPE target vocabulary size. `0` selects character-level
    /// tokenization (legacy behaviour); any value `>= 256` trains a BPE
    /// tokenizer of that size and stores it inside the model.
    pub vocab_size: usize,
    /// Decoupled (AdamW) weight-decay coefficient applied to weight matrices
    /// (T7). `0.0` disables it; typical values are 0.01–0.1.
    pub weight_decay: f32,
    /// FFN-hidden dropout probability used during training (T7), in `[0, 1)`.
    /// `0.0` disables it; inference is always dropout-free.
    pub dropout: f32,
    /// Tokens between training-window starts. `0` = `context_len`
    /// (non-overlapping: one epoch sees each token once). `1` = the legacy
    /// fully-overlapping window, where an epoch costs ≈`context_len`× more.
    pub window_stride: usize,
    /// Training budget in tokens (`steps × batch_size × context_len`). `0`
    /// trains for `epochs`; otherwise `epochs` is ignored and training stops
    /// once the budget is spent, mid-epoch if need be.
    pub max_tokens: u64,
    /// Int8 quantization-aware training.
    pub qat: bool,
    /// Global-norm gradient clipping threshold; `0.0` disables it.
    pub grad_clip: f32,
    /// Linear warmup then cosine decay to 0 over the whole run (`false` =
    /// fixed `lr`).
    pub cosine_lr: bool,
    /// Warmup steps for `cosine_lr`.
    pub warmup_steps: u64,
    /// Tie the LM head to the token embedding (saves `vocab × embed` params).
    pub weight_tying: bool,
    /// BPE tokenizer file: loaded when it exists, otherwise trained and
    /// written there, so later runs skip tokenizer training. Empty = train in
    /// memory every run. Ignored for character-level (`vocab_size == 0`).
    pub tokenizer_path: String,
    /// Training-checkpoint file (weights + Adam state + RNG). Empty disables.
    pub checkpoint_path: String,
    /// Checkpoint every this many optimizer steps (and always at the end);
    /// `0` = only at the end.
    pub checkpoint_every: u64,
    /// Resume from `checkpoint_path` when it exists. The checkpoint fixes the
    /// architecture; its vocab and context must match this run's.
    pub resume: bool,
    /// Print a `[train] step S/T  tokens/s R  elapsed Xs` line every this many
    /// optimizer steps; `0` = off.
    pub log_every_steps: u64,
    /// Write one CSV row per optimizer step (`step,epoch,loss,lr,grad_norm,tokens_per_sec,
    /// elapsed`) to this file; empty = off. A resumed run appends. Turning it on measures
    /// the gradient norm each step, which does not change the trained weights.
    pub metrics_csv: String,
    /// Graceful stop (deadline, stop file, cancel flag), polled after every
    /// optimizer step. On a stop the run checkpoints (if `checkpoint_path` is set)
    /// and returns the model as trained so far; [`StopCondition::stopped`] says
    /// where. The default never stops.
    pub stop: StopCondition,
    /// Skip the up-front memory refusal (training peaks above 16 GB or above three quarters
    /// of the free RAM). For a caller that has shown the user the estimate and been told to go
    /// on anyway (the GUI's "I know, try anyway"); the operating system may kill the process
    /// if the run really does not fit. The CLI never sets it. Default `false`.
    pub skip_memory_check: bool,
    /// Opaque identity of the training corpus (the CLI and GUI pass `sha256:<hex>` of the
    /// file). Stored in the checkpoint as `ferrum.ckpt.corpus_id`; a `resume` is refused when
    /// both the checkpoint and this run have one and they differ. `None` (default) = not
    /// recorded and not checked.
    pub corpus_id: Option<String>,
}
