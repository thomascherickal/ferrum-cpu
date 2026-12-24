//! One AdamW step over a sequence or a minibatch.
use crate::error::{InferError, Result};
use crate::llm_train::passes::seq_grad_flat;
use crate::llm_train::LlamaTrainer;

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
    pub(super) fn train_batch_seeded(&mut self, batch: &[&[usize]], base_seed: u64) -> Result<f32> {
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
        let res = (|| -> Result<f32> {
            let mut total = 0.0f32;
            for (si, seq) in batch.iter().enumerate() {
                let seed = base_seed.wrapping_add(si as u64 + 1);
                let (loss, flat) = seq_grad_flat(&self.model, seq, dropout, seed)?;
                self.grads.add_assign_flat(&flat);
                total += loss;
            }
            Ok(total)
        })();
        if let Some(snap) = &masters {
            self.restore_weights(snap);
        }
        let total = res?;
        let inv_b = 1.0 / batch.len() as f32;
        self.grads.scale(inv_b);
        self.apply_step();
        Ok(total * inv_b)
    }
}
