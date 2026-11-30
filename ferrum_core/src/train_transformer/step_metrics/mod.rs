//! Per-step training metrics for drivers (CSV logs, progress lines). Everything here is off by
//! default: with no tracking requested the step does exactly the arithmetic it did before.
use crate::train_transformer::TransformerNet;

/// What the last optimizer step measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    /// Mean training loss of the step's minibatch.
    pub loss: f32,
    /// Global L2 gradient norm before clipping. `None` unless clipping is on or
    /// [`TransformerNet::set_track_grad_norm`] was called (the norm costs one pass over the gradients).
    pub grad_norm: Option<f32>,
}

#[derive(Clone, Default)]
pub(super) struct MetricsState {
    track_grad_norm: bool,
    last: Option<StepMetrics>,
}

impl TransformerNet {
    /// Measure the gradient norm every step even without clipping. Off by default.
    pub fn set_track_grad_norm(&mut self, on: bool) {
        self.metrics.track_grad_norm = on;
    }

    /// The metrics of the most recent step of the built-in epoch helpers
    /// ([`train_transformer_steps`](crate::train_transformer_steps)); read it from the step hook.
    pub fn last_step_metrics(&self) -> Option<StepMetrics> {
        self.metrics.last
    }

    /// Clip the gradients as configured and record this step's metrics.
    pub(super) fn finish_grads(&mut self, loss: f32) {
        let grad_norm = match self.grad_clip {
            Some(max_norm) => Some(self.clip_grad_norm(max_norm)),
            None if self.metrics.track_grad_norm => {
                // A zero budget never rescales: this only measures.
                Some(crate::optim::clip_grad_norm(
                    &mut self.grad_tensors_mut(),
                    0.0,
                ))
            }
            None => None,
        };
        self.metrics.last = Some(StepMetrics { loss, grad_norm });
    }
}

#[cfg(test)]
mod tests;
