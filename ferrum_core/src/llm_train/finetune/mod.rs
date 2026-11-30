//! Training steps, batches and (threaded) fine-tuning epochs.
use crate::error::{InferError, Result};
#[cfg(not(target_arch = "wasm32"))]
use crate::llm::LlamaModel;
use crate::llm_train::passes::seq_grad_flat;
use crate::llm_train::LlamaTrainer;
use crate::rng::Rng;

impl LlamaTrainer {
    /// One AdamW step on a single sequence. Returns the pre-step loss.
    pub fn train_step(&mut self, tokens: &[usize]) -> Result<f32> {
        self.train_batch(&[tokens])
    }

    /// One AdamW step over a minibatch of sequences. The per-sequence gradients
    /// (each already a per-position mean) are averaged across the batch, so the
    /// update matches the mean loss. Returns the mean pre-step loss.
    ///
    /// With QAT enabled the gradients are computed at int8-snapped weights and
    /// the f32 masters are updated (straight-through estimator).
    pub fn train_batch(&mut self, batch: &[&[usize]]) -> Result<f32> {
        self.train_batch_seeded(batch, 0)
    }

    /// Like [`LlamaTrainer::train_batch`] but with an explicit dropout-mask base
    /// seed (each sequence offset from it). `seed = 0` with dropout off is the
    /// plain deterministic path.
    fn train_batch_seeded(&mut self, batch: &[&[usize]], base_seed: u64) -> Result<f32> {
        if batch.is_empty() {
            return Err(InferError::DimMismatch("empty minibatch".into()));
        }
        let dropout = self.dropout;
        let masters = if self.qat {
            let snap = self.snapshot_weights();
            self.fake_quantize_weights();
            Some(snap)
        } else {
            None
        };

        self.grads.clear();
        let mut total = 0.0f32;
        for (si, seq) in batch.iter().enumerate() {
            let seed = base_seed.wrapping_add(si as u64 + 1);
            let (loss, flat) = seq_grad_flat(&self.model, seq, dropout, seed)?;
            self.grads.add_assign_flat(&flat);
            total += loss;
        }
        let inv_b = 1.0 / batch.len() as f32;
        self.grads.scale(inv_b);

        if let Some(snap) = &masters {
            self.restore_weights(snap);
        }
        self.apply_step();
        Ok(total * inv_b)
    }

    /// One epoch of minibatch AdamW over a token stream. Each example is a window
    /// of `seq_len` tokens (next-token targets at every interior position); the
    /// windows are shuffled and drawn without replacement, so an epoch covers the
    /// corpus once. Returns the mean loss. `seq_len` is capped at the model's
    /// `context_len`.
    pub fn finetune_epoch(
        &mut self,
        tokens: &[usize],
        seq_len: usize,
        batch_size: usize,
        rng: &mut Rng,
    ) -> Result<f32> {
        self.finetune_epoch_threaded(tokens, seq_len, batch_size, rng, 1)
    }

    /// Data-parallel [`LlamaTrainer::finetune_epoch`]: each minibatch is split
    /// into up to `threads` shards run concurrently on `std::thread::scope`,
    /// their gradients summed in a fixed shard order, and one AdamW step applied.
    /// `threads <= 1` is the serial path, bit-for-bit. On `wasm32` it always runs
    /// serially.
    pub fn finetune_epoch_threaded(
        &mut self,
        tokens: &[usize],
        seq_len: usize,
        batch_size: usize,
        rng: &mut Rng,
        threads: usize,
    ) -> Result<f32> {
        self.finetune_epoch_until(tokens, seq_len, batch_size, rng, threads, &mut |_| false)
            .map(|(loss, _)| loss)
    }

    /// [`LlamaTrainer::finetune_epoch_threaded`] that asks `stop(step_count)`
    /// after every optimizer step and ends the epoch early when it answers
    /// `true`. Returns the mean loss over the steps run and whether it stopped.
    /// With `stop` always `false` it is bit-for-bit the plain epoch. Each epoch records
    /// where it began (saved as `ferrum.ckpt.epoch_rng`); the first epoch after loading a
    /// checkpoint written inside an epoch replays that epoch's window order and skips the
    /// steps already done, so the resumed run is bit-identical to an uninterrupted one.
    pub fn finetune_epoch_until(
        &mut self,
        tokens: &[usize],
        seq_len: usize,
        batch_size: usize,
        rng: &mut Rng,
        threads: usize,
        stop: &mut dyn FnMut(u64) -> bool,
    ) -> Result<(f32, bool)> {
        let seq_len = seq_len.min(self.model.cfg.context_len).max(2);
        if tokens.len() < seq_len {
            return Err(InferError::DimMismatch(format!(
                "need at least seq_len = {seq_len} tokens, got {}",
                tokens.len()
            )));
        }
        let batch_size = batch_size.max(1);
        let num_windows = tokens.len() - seq_len + 1;
        let steps = num_windows.div_ceil(batch_size);
        // A fresh epoch shuffles; the first one after a mid-epoch checkpoint replays its order.
        let (perm, skip) = self.epoch_plan(num_windows, steps, rng);
        let dropout = self.dropout;
        let mut total = 0.0f32;
        let mut done = 0usize;

        for step in skip..steps {
            let idxs = &perm[step * batch_size..((step + 1) * batch_size).min(num_windows)];
            let windows: Vec<&[usize]> = idxs.iter().map(|&s| &tokens[s..s + seq_len]).collect();
            let base_seed = if dropout > 0.0 { rng.next_u64() } else { 0 };
            let loss = self.step_over_windows(&windows, base_seed, threads)?;
            total += loss;
            done += 1;
            if stop(self.step_count()) {
                return Ok((total / done as f32, true));
            }
        }
        Ok((total / done as f32, false))
    }

    /// Shared gradient computation for one minibatch of already-sliced windows,
    /// optionally across threads, followed by a single AdamW step. Returns the
    /// mean loss over the batch.
    fn step_over_windows(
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
            let per = n.div_ceil(nshards);
            // Each shard returns (loss_sum, summed flat grads) over its windows.
            let results: Vec<Result<(f32, Vec<f32>)>> = std::thread::scope(|scope| {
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
            });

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
            let mut summed = summed.expect("at least one shard runs");
            let inv_b = 1.0 / n as f32;
            for x in &mut summed {
                *x *= inv_b;
            }

            if let Some(snap) = &masters {
                self.restore_weights(snap);
            }
            self.grads.load_flat(&summed);
            self.apply_step();
            Ok(loss_total * inv_b)
        }
    }
}

#[cfg(test)]
mod tests;
