use super::*;

/// The settings of one fine-tune run. [`LlamaTrainer::begin_run`] checks them against a
/// resumed checkpoint and records them in the next one.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneRun {
    /// `sha256:<hex>` of the corpus file (`ferrum.ckpt.corpus_id`), if known.
    pub corpus_id: Option<String>,
    /// Sequences per optimizer step (values below 1 are treated as 1).
    pub batch: usize,
    /// Window length (capped at the model's context, at least 2).
    pub seq: usize,
    /// Learning rate (the peak rate when warmup is on).
    pub lr: f32,
    /// Warmup steps of the cosine schedule; `0` keeps a fixed learning rate.
    pub warmup: u64,
    /// Global-norm gradient-clipping threshold; a value of `0` or less disables clipping.
    pub clip: f32,
    /// Decoupled (AdamW) weight-decay coefficient.
    pub weight_decay: f32,
    /// FFN-hidden dropout probability during training.
    pub dropout: f32,
}

/// What a resume prints when the `.flck` predates the recorded run (an older Ferrum wrote it).
pub(crate) const OLD_CHECKPOINT_NOTE: &str =
    "note: the checkpoint predates its recorded corpus, epoch and training settings; none \
     could be checked, and a resume from the middle of an epoch starts a fresh one, so the \
     result may differ from an uninterrupted run";

/// The run state a trainer carries between checkpoints.
#[derive(Debug, Default)]
pub(crate) struct RunState {
    pub(super) corpus_id: Option<String>,
    pub(super) settings: Option<RunSettings>,
    /// The window length (`ferrum.ckpt.window_len`).
    pub(super) window: Option<u64>,
    pub(crate) epoch_start: Option<EpochStart>,
    /// Set by a checkpoint load: the next epoch replays the interrupted one.
    pub(super) replay: bool,
    pub(super) resumed: bool,
}

impl RunState {
    pub(crate) fn write(&self, b: &mut GgufBuilder) {
        if let Some(id) = &self.corpus_id {
            ckpt::put_str(b, "corpus_id", id);
        }
        if let Some(s) = &self.settings {
            s.write(b);
        }
        if let Some(w) = self.window {
            ckpt::put_u64s(b, "window_len", &[w]);
        }
        if let Some(e) = self.epoch_start {
            e.write(b);
        }
    }

    /// The state of a checkpoint taken at `step` (every key optional).
    pub(crate) fn read(g: &Gguf, step: u64) -> Result<Self> {
        Ok(Self {
            corpus_id: ckpt::get_str(g, "corpus_id")?,
            settings: RunSettings::read(g)?,
            window: read_one(g, "window_len")?,
            epoch_start: EpochStart::read(g, step)?,
            replay: true,
            resumed: true,
        })
    }
}
