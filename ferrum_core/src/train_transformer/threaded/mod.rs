//! Data-parallel (sharded) training epochs with a deterministic gradient reduction.
use crate::error::Result;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::epoch::train_transformer_steps;
#[cfg(not(target_arch = "wasm32"))]
use crate::train_transformer::epoch::{check_loss_finite, StepHook};
#[cfg(not(target_arch = "wasm32"))]
use crate::train_transformer::source::TokenSource;
use crate::train_transformer::TransformerNet;
#[cfg(not(target_arch = "wasm32"))]
use crate::verbose;

/// Data-parallel version of [`train_transformer_epoch`](super::train_transformer_epoch): each minibatch is split
/// into up to `threads` shards processed concurrently on separate OS threads,
/// then their gradients are summed and a single Adam update is applied.
///
/// Parallelism is **across training examples** (sequences), complementing the
/// per-matmul row parallelism in [`crate::ops::matmul`]. It is built only on
/// `std::thread::scope` — no external crates, no `unsafe`. Each shard clones the
/// network (cheap relative to forward/backward for non-trivial models), computes
/// gradients over its sequences against the shared weights, and the partial
/// gradients are reduced in a **fixed shard order**, so a run is reproducible for
/// a given `threads` value. With `threads <= 1` (or a single sequence) this is
/// bit-for-bit identical to [`train_transformer_epoch`](super::train_transformer_epoch); with more threads the
/// only differences are the floating-point regrouping of the gradient sum.
///
/// The RNG is drawn exactly as in the serial path (the whole minibatch is
/// sampled up front, then sharded), so the sequence of training windows does not
/// depend on the thread count. QAT semantics are preserved: weights are
/// int8-snapped on the shared master before the shards fork, and the fp32
/// masters are restored before the optimizer step.
///
/// On `wasm32` (no threads) this transparently runs the serial path.
pub fn train_transformer_epoch_threaded(
    net: &mut TransformerNet,
    tokens: &[usize],
    batch_size: usize,
    adam: &Adam,
    rng: &mut Rng,
    threads: usize,
) -> Result<f32> {
    train_transformer_steps(
        net,
        tokens,
        batch_size,
        adam,
        rng,
        threads,
        usize::MAX,
        &mut |_, _| Ok(true),
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn epoch_sharded<S: TokenSource>(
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
    {
        use crate::loss::softmax_cross_entropy;
        let nshards = threads.max(1).min(batch_size.max(1));
        let t = net.context_len();
        // Same per-epoch shuffle as the serial path (T4): identical RNG use, so
        // a fixed seed gives the same minibatches regardless of thread count.
        let (perm, skip) = net.epoch_plan(tokens.len(), rng, replay)?;
        let num_windows = perm.len();
        let steps = num_windows
            .div_ceil(batch_size)
            .min(skip.saturating_add(max_steps));
        let mut total = 0.0f32;
        let mut done = 0usize;

        for step in skip..steps {
            // The step's minibatch is the next slice of the permutation (the
            // final batch may be smaller than `batch_size`).
            let batch = &perm[step * batch_size..((step + 1) * batch_size).min(num_windows)];
            let cur_bs = batch.len();
            let total_rows = (cur_bs * t) as f32;
            let mut input = Vec::with_capacity(cur_bs * t);
            let mut targets = Vec::with_capacity(cur_bs * t);
            for &start in batch {
                tokens.cut(start, t, &mut input, &mut targets)?;
            }

            // Weight tying: mirror tok_embᵀ into the shared head before forking,
            // so every shard's forward sees the tied head (T9).
            net.sync_tied_head();
            // QAT: snap the shared master weights before forking the shards, so
            // every shard's forward/backward runs at the int8 grid.
            let masters = if net.qat_enabled() {
                let snapshot = net.snapshot_weights();
                net.fake_quantize_weights();
                Some(snapshot)
            } else {
                None
            };

            // FFN dropout (T7): one base mask seed per step, offset per shard so
            // each shard's examples get independent masks. RNG is untouched off.
            let dropout = net.dropout;
            let base_seed = if dropout > 0.0 { rng.next_u64() } else { 0 };

            let per = cur_bs.div_ceil(nshards);
            let net_ref: &TransformerNet = net;
            let input_ref = &input;
            let targets_ref = &targets;

            // Each shard returns its weighted (loss, flat-gradients). Weighting by
            // shard_rows / total_rows makes the summed result equal the serial
            // gradient, which normalises by the full batch's row count.
            let results: Vec<Result<(f32, Vec<f32>)>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut w0 = 0usize;
                while w0 < cur_bs {
                    let w1 = (w0 + per).min(cur_bs);
                    handles.push(scope.spawn(move || -> Result<(f32, Vec<f32>)> {
                        // Share the master weights read-only (no clone): forward
                        // and backward_grads borrow `net_ref` and allocate only a
                        // flat gradient buffer (≈4 B/param) instead of a full
                        // network copy (weights+grad+Adam moments ≈16 B/param).
                        let sub_in = &input_ref[w0 * t..w1 * t];
                        let sub_tg = &targets_ref[w0 * t..w1 * t];
                        let (logits, cache) = net_ref.forward_train(
                            sub_in,
                            dropout,
                            base_seed.wrapping_add(w0 as u64 + 1),
                        )?;
                        let (loss, dlogits) = softmax_cross_entropy(&logits, sub_tg)?;
                        let shard_rows = ((w1 - w0) * t) as f32;
                        let weight = shard_rows / total_rows;
                        let mut g = net_ref.backward_grads(&dlogits, &cache)?;
                        for x in &mut g {
                            *x *= weight;
                        }
                        Ok((loss * weight, g))
                    }));
                    w0 = w1;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("ferrum: training worker thread panicked"))
                    .collect()
            });

            // Reduce in deterministic shard order (independent of scheduling).
            let mut summed: Option<Vec<f32>> = None;
            let mut step_loss = 0.0f32;
            for r in results {
                let (loss, g) = r?;
                step_loss += loss;
                match &mut summed {
                    None => summed = Some(g),
                    Some(acc) => {
                        for (a, b) in acc.iter_mut().zip(&g) {
                            *a += b;
                        }
                    }
                }
            }
            let summed = summed.expect("at least one shard always runs");
            check_loss_finite(step_loss, net.step_count() + 1)?;

            if let Some(snapshot) = &masters {
                net.restore_weights(snapshot);
            }
            net.load_grads(&summed);
            // Sum the head gradient back into the shared embedding (T9).
            net.fold_tied_head_grad();
            net.finish_grads(step_loss);
            net.step(adam)?;
            total += step_loss;
            done += 1;
            if !on_step(net, rng)? {
                break;
            }
        }

        let avg = total / done.max(1) as f32;
        if verbose::is_verbose() {
            vprintln!("[train_transformer::epoch_threaded] shards={nshards}, steps={done}, mean loss={avg:.6}");
        }
        Ok(avg)
    }
}

#[cfg(test)]
mod tests;
