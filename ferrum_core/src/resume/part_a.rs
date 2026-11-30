use super::*;

/// An optional one-number key (`[v]`): `None` when absent, an error when malformed.
pub(crate) fn read_one(g: &crate::gguf::Gguf, k: &str) -> Result<Option<u64>> {
    match ckpt::get_u64s(g, k)? {
        None => Ok(None),
        Some(&[v]) => Ok(Some(v)),
        Some(_) => Err(InferError::Format(format!(
            "checkpoint key 'ferrum.ckpt.{k}' is not one number"
        ))),
    }
}

/// Refuse a resume whose `--{name}` differs from the checkpoint's: it would be a different run.
pub(crate) fn refuse_changed(name: &str, was: u64, is: u64) -> Result<()> {
    if was == is {
        return Ok(());
    }
    Err(InferError::DimMismatch(format!(
        "--{name} is {is} but the checkpoint was trained with {name} {was}; a \
         resume with another {name} is a different run (window order and step \
         count change). Resume with --{name} {was}, or start a new run"
    )))
}

/// Refuse a resume on another corpus when both the checkpoint and the run have an id.
/// `hint` ends the message (what the caller's corpora are).
pub(crate) fn check_corpus(was: Option<&str>, now: Option<&str>, hint: &str) -> Result<()> {
    match (was, now) {
        (Some(was), Some(now)) if was != now => Err(InferError::DimMismatch(format!(
            "the checkpoint was trained on corpus {was}, this run's corpus is {now}; \
             resume on the corpus it was started with{hint}"
        ))),
        _ => Ok(()),
    }
}

/// The start of the epoch a checkpoint was written in (`ferrum.ckpt.epoch_rng`, stored as
/// `[rng, step, epoch]`): the RNG state its window order was drawn from, the optimizer step
/// it began after, and its 1-based number. Epochs are not all the same length (a stride
/// above 1 draws a random grid phase per epoch), so the step and the number are stored
/// rather than derived from the step count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EpochStart {
    pub(crate) rng: u64,
    pub(crate) step: u64,
    pub(crate) epoch: u64,
}

impl EpochStart {
    /// Read it from a checkpoint taken at `step`: absent in checkpoints older than the key,
    /// an error when malformed or later than the checkpoint itself.
    pub(crate) fn read(g: &crate::gguf::Gguf, step: u64) -> Result<Option<Self>> {
        match ckpt::get_u64s(g, "epoch_rng")? {
            None => Ok(None),
            Some(&[rng, start, epoch]) if start <= step && epoch >= 1 => Ok(Some(Self {
                rng,
                step: start,
                epoch,
            })),
            Some(_) => Err(InferError::Format(
                "checkpoint key 'ferrum.ckpt.epoch_rng' is not [rng, step, epoch]".into(),
            )),
        }
    }

    pub(crate) fn write(&self, b: &mut crate::gguf_write::GgufBuilder) {
        ckpt::put_u64s(b, "epoch_rng", &[self.rng, self.step, self.epoch]);
    }
}

/// The training settings a checkpoint was written under (`ferrum.ckpt.batch_size`,
/// `ferrum.ckpt.window_stride`, `ferrum.ckpt.lr_settings`), so a `--resume` can tell when they
/// changed. A different batch or stride changes the window order and the step count, so a
/// resume refuses it; the learning-rate settings may change and are only noted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RunSettings {
    pub(crate) batch: u64,
    /// Effective stride (`--stride 0` already resolved to the context length).
    pub(crate) stride: u64,
    pub(crate) lr: f32,
    pub(crate) cosine: bool,
    pub(crate) warmup: u64,
    pub(crate) clip: f32,
    pub(crate) weight_decay: f32,
    pub(crate) dropout: f32,
}
