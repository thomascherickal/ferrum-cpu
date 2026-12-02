//! One data-parallel epoch: minibatches split into shards on scoped threads.
use super::shards::{reduce_shards, shard_grads};
use crate::error::Result;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::epoch::{check_loss_finite, StepHook};
use crate::train_transformer::source::TokenSource;
use crate::train_transformer::TransformerNet;
use crate::verbose;

#[allow(clippy::too_many_arguments)]
pub(in crate::train_transformer) fn epoch_sharded<S: TokenSource>(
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

            let results = shard_grads(
                net, &input, &targets, cur_bs, nshards, t, dropout, base_seed,
            );
            let (step_loss, summed) = reduce_shards(results)?;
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
