//! One minibatch of sliced windows: gradients (optionally threaded) and a step.
#[cfg(not(target_arch = "wasm32"))]
use super::shards::shard_grads;
use crate::error::Result;
#[cfg(not(target_arch = "wasm32"))]
use crate::llm::LlamaModel;
use crate::llm_train::LlamaTrainer;

impl LlamaTrainer {
    /// Shared gradient computation for one minibatch of already-sliced windows,
    /// optionally across threads, followed by a single AdamW step. Returns the
    /// mean loss over the batch.
    pub(super) fn step_over_windows(
        &mut self,
        windows: &[&[usize]],
        base_seed: u64,
        threads: usize,
    ) -> Result<f32> {
        // No threads on wasm: always take the serial accumulator path.
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            self.train_batch_seeded(windows, base_seed)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let nshards = threads.max(1).min(windows.len().max(1));
            // One shard (or a single-window batch) is exactly the serial path.
            if nshards <= 1 {
                return self.train_batch_seeded(windows, base_seed);
            }

            let dropout = self.dropout;
            let masters = if self.qat {
                let snap = self.snapshot_weights();
                self.fake_quantize_weights();
                Some(snap)
            } else {
                None
            };

            let model_ref: &LlamaModel = &self.model;
            let n = windows.len();
            // Each shard returns (loss_sum, summed flat grads) over its windows.
            let results: Vec<Result<(f32, Vec<f32>)>> =
                shard_grads(model_ref, windows, nshards, base_seed, dropout);

            let res = (|| -> Result<(f32, Vec<f32>)> {
                let mut summed: Option<Vec<f32>> = None;
                let mut loss_total = 0.0f32;
                for r in results {
                    let (loss, flat) = r?;
                    loss_total += loss;
                    match &mut summed {
                        None => summed = Some(flat),
                        Some(a) => {
                            for (x, y) in a.iter_mut().zip(&flat) {
                                *x += y;
                            }
                        }
                    }
                }
                Ok((loss_total, summed.expect("at least one shard runs")))
            })();
            if let Some(snap) = &masters {
                self.restore_weights(snap);
            }
            let (loss_total, mut summed) = res?;
            let inv_b = 1.0 / n as f32;
            for x in &mut summed {
                *x *= inv_b;
            }
            self.grads.load_flat(&summed);
            self.apply_step();
            Ok(loss_total * inv_b)
        }
    }
}
