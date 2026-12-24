use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn epoch_serial<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &mut S,
    batch_size: usize,
    adam: &Adam,
    rng: &mut Rng,
    max_steps: usize,
    replay: Option<(Rng, usize)>,
    on_step: &mut StepHook,
) -> Result<f32> {
    use crate::error::InferError;
    use crate::loss::softmax_cross_entropy;
    if batch_size == 0 {
        return Err(InferError::DimMismatch("batch_size must be > 0".into()));
    }
    let t = net.context_len();
    // Shuffle the epoch's windows once and draw minibatches without
    // replacement (T4), so an epoch visits every window exactly once.
    let (perm, skip) = net.epoch_plan(tokens.len(), rng, replay)?;
    let num_windows = perm.len();
    let steps = num_windows
        .div_ceil(batch_size)
        .min(skip.saturating_add(max_steps));
    let mut total = 0.0f32;
    let mut done = 0usize;
    for step in skip..steps {
        let batch = &perm[step * batch_size..((step + 1) * batch_size).min(num_windows)];
        let mut input = Vec::with_capacity(batch.len() * t);
        let mut targets = Vec::with_capacity(batch.len() * t);
        for &start in batch {
            tokens.cut(start, t, &mut input, &mut targets)?;
        }
        // Weight tying: mirror tok_embᵀ into the head before the forward (T9).
        net.sync_tied_head();
        // QAT: gradients are computed at the int8-snapped weights, but the
        // optimizer updates the fp32 masters (straight-through estimator).
        let masters = if net.qat_enabled() {
            let snapshot = net.snapshot_weights();
            net.fake_quantize_weights();
            Some(snapshot)
        } else {
            None
        };
        // FFN dropout (T7): draw a per-step mask seed only when enabled, so the
        // RNG stream (and thus reproducibility) is untouched when dropout is off.
        let dropout = net.dropout;
        let drop_seed = if dropout > 0.0 { rng.next_u64() } else { 0 };
        let res = (|| -> Result<f32> {
            let (logits, cache) = net.forward_train(&input, dropout, drop_seed)?;
            let (loss, dlogits) = softmax_cross_entropy(&logits, &targets)?;
            check_loss_finite(loss, net.step_count() + 1)?;
            net.zero_grad();
            net.backward(&dlogits, &cache)?;
            Ok(loss)
        })();
        if let Some(snapshot) = &masters {
            net.restore_weights(snapshot);
        }
        let loss = res?;
        // Sum the head gradient back into the shared embedding (T9).
        net.fold_tied_head_grad();
        net.finish_grads(loss);
        net.step(adam)?;
        total += loss;
        done += 1;
        if !on_step(net, rng)? {
            break;
        }
    }
    let avg = total / done.max(1) as f32;
    if verbose::is_verbose() {
        vprintln!(
            "[train_transformer::epoch] steps={}, mean loss={:.6}",
            done,
            avg
        );
    }
    Ok(avg)
}
