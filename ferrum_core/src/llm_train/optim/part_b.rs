use super::*;

impl LlamaTrainer {
    /// Run one AdamW step from the gradients currently in `self.grads`
    /// (clipping first if configured).
    pub(in super::super) fn apply_step(&mut self) {
        if let Some(max) = self.grad_clip {
            self.clip_grad_norm(max);
        }
        self.optimizer_step();
    }
}
