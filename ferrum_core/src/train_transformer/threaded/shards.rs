//! Per-shard gradients of one minibatch, and their fixed-order reduction.
use crate::error::Result;
use crate::loss::softmax_cross_entropy;
use crate::train_transformer::TransformerNet;

/// Each shard returns its weighted (loss, flat-gradients). Weighting by
/// shard_rows / total_rows makes the summed result equal the serial
/// gradient, which normalises by the full batch's row count.
#[allow(clippy::too_many_arguments)]
pub(super) fn shard_grads(
    net_ref: &TransformerNet,
    input_ref: &[usize],
    targets_ref: &[usize],
    cur_bs: usize,
    nshards: usize,
    t: usize,
    dropout: f32,
    base_seed: u64,
) -> Vec<Result<(f32, Vec<f32>)>> {
    let total_rows = (cur_bs * t) as f32;
    let per = cur_bs.div_ceil(nshards);
    std::thread::scope(|scope| {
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
    })
}

/// Reduce in deterministic shard order (independent of scheduling); returns the
/// step loss and the summed gradients.
pub(super) fn reduce_shards(results: Vec<Result<(f32, Vec<f32>)>>) -> Result<(f32, Vec<f32>)> {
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
    Ok((step_loss, summed))
}
