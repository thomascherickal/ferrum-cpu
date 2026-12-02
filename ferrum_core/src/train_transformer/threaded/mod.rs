//! Data-parallel (sharded) training epochs with a deterministic gradient reduction.
#[cfg(not(target_arch = "wasm32"))]
mod sharded;
#[cfg(not(target_arch = "wasm32"))]
mod shards;

#[cfg(not(target_arch = "wasm32"))]
pub(super) use self::sharded::epoch_sharded;
use crate::error::Result;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::epoch::train_transformer_steps;
use crate::train_transformer::TransformerNet;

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

#[cfg(test)]
mod tests;
