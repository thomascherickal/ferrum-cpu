//! Fine-tuning epochs: serial, threaded and stoppable.
use crate::error::{InferError, Result};
use crate::llm_train::LlamaTrainer;
use crate::rng::Rng;

impl LlamaTrainer {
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
}
