//! Per-shard gradient sums of one minibatch, on scoped threads.
use crate::error::Result;
use crate::llm::LlamaModel;
use crate::llm_train::passes::seq_grad_flat;

/// Split `windows` into up to `nshards` shards run on `std::thread::scope`;
/// each shard returns (loss_sum, summed flat grads) over its windows, in shard order.
pub(super) fn shard_grads(
    model_ref: &LlamaModel,
    windows: &[&[usize]],
    nshards: usize,
    base_seed: u64,
    dropout: f32,
) -> Vec<Result<(f32, Vec<f32>)>> {
    let n = windows.len();
    let per = n.div_ceil(nshards);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut w0 = 0usize;
        while w0 < n {
            let w1 = (w0 + per).min(n);
            let shard = &windows[w0..w1];
            let off = w0;
            handles.push(scope.spawn(move || -> Result<(f32, Vec<f32>)> {
                let mut acc: Option<Vec<f32>> = None;
                let mut loss_sum = 0.0f32;
                for (i, seq) in shard.iter().enumerate() {
                    let seed = base_seed.wrapping_add((off + i) as u64 + 1);
                    let (loss, flat) = seq_grad_flat(model_ref, seq, dropout, seed)?;
                    loss_sum += loss;
                    match &mut acc {
                        None => acc = Some(flat),
                        Some(a) => {
                            for (x, y) in a.iter_mut().zip(&flat) {
                                *x += y;
                            }
                        }
                    }
                }
                Ok((loss_sum, acc.expect("each shard has ≥1 window")))
            }));
            w0 = w1;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("ferrum: finetune worker thread panicked"))
            .collect()
    })
}
