//! Where a resumed run picks up, and the note for an old checkpoint.
use crate::error::Result;
use crate::rng::Rng;
use crate::train_transformer::{EpochStart, TransformerNet};

/// Where a resumed net picks up: the epochs already finished, the steps an older checkpoint
/// has done in the current epoch (it is reshuffled), and for a checkpoint written inside an
/// epoch, that epoch's start and the steps done in it (its window order is replayed).
pub(super) type ResumePoint = (usize, u64, Option<(EpochStart, usize)>);

pub(super) fn resume_point(
    net: &TransformerNet,
    n_tokens: usize,
    batch: usize,
    steps_per_epoch: u64,
) -> Result<ResumePoint> {
    let step = net.step_count();
    let Some(start) = net.epoch_start else {
        let partial = step % steps_per_epoch;
        if partial > 0 {
            crate::verbose::log_line(&reshuffle_note(step)); // also reaches a GUI log sink
        }
        return Ok(((step / steps_per_epoch) as usize, partial, None));
    };
    // The epoch's real length: with a stride above 1 it varies with the drawn grid phase.
    let order = net.epoch_window_starts(n_tokens, &mut Rng::from_state(start.rng))?;
    let done = (step - start.step) as usize;
    Ok(if done < order.len().div_ceil(batch) {
        (start.epoch as usize - 1, 0, Some((start, done)))
    } else {
        // Written on the epoch's last step: it is finished and the next one starts fresh.
        (start.epoch as usize, 0, None)
    })
}

/// What a resume from a checkpoint without `ferrum.ckpt.epoch_rng` (written before Ferrum
/// stored it) prints: the rest of its epoch runs in a fresh order, so the result is close
/// to, not bit-identical with, an uninterrupted run.
pub(super) fn reshuffle_note(step: u64) -> String {
    format!(
        "note: the checkpoint (step {step}) predates ferrum.ckpt.epoch_rng; the rest of its \
         epoch is reshuffled, so the result will differ slightly from an uninterrupted run"
    )
}
