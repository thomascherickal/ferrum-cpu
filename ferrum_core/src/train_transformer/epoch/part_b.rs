use super::*;

/// One epoch (see [`train_transformer_epoch_threaded`](super::super::train_transformer_epoch_threaded)) that stops after at
/// most `max_steps` optimizer steps and calls `on_step` after each one, so a
/// driver can enforce a token/step budget mid-epoch and checkpoint as it goes.
/// Returns the mean loss over the steps actually run (fewer if `on_step` ends
/// the epoch early).
#[allow(clippy::too_many_arguments)]
pub fn train_transformer_steps(
    net: &mut TransformerNet,
    tokens: &[usize],
    batch_size: usize,
    adam: &Adam,
    rng: &mut Rng,
    threads: usize,
    max_steps: usize,
    on_step: &mut StepHook,
) -> Result<f32> {
    steps_over(
        net,
        &mut { tokens },
        batch_size,
        adam,
        rng,
        threads,
        max_steps,
        None,
        on_step,
    )
}

/// [`train_transformer_steps`] over any [`TokenSource`] (ids in memory or streamed from disk).
/// `replay` resumes an epoch part-way (see [`TransformerNet::epoch_plan`]); `max_steps`
/// counts the steps run now, not the ones skipped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn steps_over<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &mut S,
    batch_size: usize,
    adam: &Adam,
    rng: &mut Rng,
    threads: usize,
    max_steps: usize,
    replay: Option<(Rng, usize)>,
    on_step: &mut StepHook,
) -> Result<f32> {
    // One shard (or a single-sequence batch, or wasm32) is the serial path.
    #[cfg(not(target_arch = "wasm32"))]
    if threads.max(1).min(batch_size.max(1)) > 1 {
        return epoch_sharded(
            net, tokens, batch_size, adam, rng, threads, max_steps, replay, on_step,
        );
    }
    let _ = threads;
    epoch_serial(
        net, tokens, batch_size, adam, rng, max_steps, replay, on_step,
    )
}
