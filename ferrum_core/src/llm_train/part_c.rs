use super::*;

impl LlamaTrainer {
    /// Whether int8 quantization-aware training is enabled.
    pub fn qat_enabled(&self) -> bool {
        self.qat
    }

    /// Number of optimizer steps applied so far (the schedule's timestep).
    pub fn step_count(&self) -> u64 {
        self.step_t
    }

    /// Total number of trainable scalar parameters.
    pub fn num_params(&self) -> usize {
        param_data_ref(&self.model).iter().map(|s| s.len()).sum()
    }

    /// A per-parameter clone of the current model weights, in canonical order.
    /// Handy for comparing training runs (e.g. verifying a resumed checkpoint
    /// matches the model it was saved from).
    pub fn model_snapshot(&self) -> Vec<Vec<f32>> {
        param_data_ref(&self.model)
            .iter()
            .map(|s| s.to_vec())
            .collect()
    }

    /// Mean next-token cross-entropy over `tokens` (position `t` predicts
    /// `tokens[t+1]`). Pure forward — no gradients, no dropout.
    pub fn loss(&self, tokens: &[usize]) -> Result<f32> {
        let cache = forward_train(&self.model, tokens, 0.0, 0)?;
        Ok(cross_entropy(&cache.logits, tokens, self.model.cfg.vocab_size).0)
    }

    /// Forward + backward over a single sequence; fills `self.grads`
    /// (dropout-free, deterministic). Returns the loss. Exposed for callers
    /// driving their own loop and used by the gradient-check tests.
    pub fn loss_and_backward(&mut self, tokens: &[usize]) -> Result<f32> {
        let cache = forward_train(&self.model, tokens, 0.0, 0)?;
        let (loss, d_logits) = cross_entropy(&cache.logits, tokens, self.model.cfg.vocab_size);
        check_loss_finite(loss)?;
        self.grads.clear();
        backward_into(&self.model, &cache, &d_logits, tokens, &mut self.grads)?;
        Ok(loss)
    }
}
