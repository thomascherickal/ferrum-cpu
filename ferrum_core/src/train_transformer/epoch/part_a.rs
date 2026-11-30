use super::*;

impl TransformerNet {
    /// Training-window start positions for one epoch over `n_tokens`, in a
    /// fresh random order. With stride > 1 the grid gets a random phase each
    /// epoch, so window boundaries differ across epochs. Stride 1 draws exactly
    /// as before (one shuffle), keeping existing runs reproducible.
    pub(crate) fn epoch_window_starts(&self, n_tokens: usize, rng: &mut Rng) -> Result<Vec<usize>> {
        let t = self.context_len;
        if n_tokens < t + 1 {
            return Err(InferError::DimMismatch(format!(
                "need at least context_len+1 = {} tokens, got {}",
                t + 1,
                n_tokens
            )));
        }
        let last = n_tokens - t - 1; // largest valid start
        let s = self.window_stride;
        let phase = if s > 1 {
            (rng.next_u64() % s as u64) as usize % (last + 1)
        } else {
            0
        };
        let count = (last - phase) / s + 1;
        Ok(rng
            .shuffled_indices(count)
            .into_iter()
            .map(|i| phase + i * s)
            .collect())
    }

    /// The epoch's window order and the steps of it already done. Normally both come fresh
    /// from `rng`; on a mid-epoch resume `replay` holds the RNG state the epoch began with
    /// and the steps done before the checkpoint, so the same order is rebuilt and resumed.
    pub(in super::super) fn epoch_plan(
        &self,
        n_tokens: usize,
        rng: &mut Rng,
        replay: Option<(Rng, usize)>,
    ) -> Result<(Vec<usize>, usize)> {
        match replay {
            Some((mut start, done)) => Ok((self.epoch_window_starts(n_tokens, &mut start)?, done)),
            None => Ok((self.epoch_window_starts(n_tokens, rng)?, 0)),
        }
    }
}

/// Aborts a run whose loss went NaN or infinite, before the update that would
/// write garbage into the weights. `step` is 1-based.
pub(in super::super) fn check_loss_finite(loss: f32, step: u64) -> Result<()> {
    if loss.is_finite() {
        Ok(())
    } else {
        Err(InferError::Diverged(format!(
            "the loss became {loss} at step {step}; lower --lr or set --clip"
        )))
    }
}

/// One epoch of minibatch Adam over a token stream. Each example is a window
/// of `context_len` tokens with next-token targets at every position.
/// Returns the mean train loss.
///
/// If the net has QAT enabled ([`TransformerNet::set_qat`]), each step runs
/// forward and backward against int8-snapped weights, then applies the Adam
/// update to the full-precision master weights (straight-through estimator),
/// so the trained model is robust to int8 export.
pub fn train_transformer_epoch(
    net: &mut TransformerNet,
    tokens: &[usize],
    batch_size: usize,
    adam: &Adam,
    rng: &mut Rng,
) -> Result<f32> {
    train_transformer_steps(
        net,
        tokens,
        batch_size,
        adam,
        rng,
        1,
        usize::MAX,
        &mut |_, _| Ok(true),
    )
}

/// Callback run after every optimizer step of [`train_transformer_steps`],
/// with the updated net and the RNG (e.g. to write a checkpoint). It returns
/// `Ok(true)` to keep going or `Ok(false)` to end the epoch after this step.
pub type StepHook<'a> = dyn FnMut(&TransformerNet, &Rng) -> Result<bool> + 'a;
