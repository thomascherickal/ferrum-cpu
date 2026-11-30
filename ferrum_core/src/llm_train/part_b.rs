use super::*;

impl LlamaTrainer {
    /// Build a trainer over `model`. Errors if any projection is still quantized
    /// (training needs f32 masters — load with `Gguf::load_llama_prec(None)`).
    /// Defaults to AdamW with `lr = 1e-4` and no weight decay; tune with the
    /// setters before training.
    pub fn new(model: LlamaModel) -> Result<Self> {
        ensure_f32_weights(&model)?;
        let grads = Buffers::zeros(&model);
        let m = Buffers::zeros(&model);
        let v = Buffers::zeros(&model);
        Ok(Self {
            model,
            grads,
            m,
            v,
            adam: Adam::new(1e-4),
            weight_decay: 0.0,
            grad_clip: None,
            lr_schedule: None,
            dropout: 0.0,
            qat: false,
            step_t: 0,
            run: Default::default(),
        })
    }

    /// Replace the optimizer settings (learning rate, betas, eps). The decoupled
    /// weight decay is taken from [`LlamaTrainer::set_weight_decay`] /
    /// `Adam::weight_decay`, whichever is non-zero.
    pub fn set_optimizer(&mut self, adam: Adam) {
        self.adam = adam;
        if adam.weight_decay != 0.0 {
            self.weight_decay = adam.weight_decay;
        }
    }

    /// Set the base learning rate (used when no schedule is active).
    pub fn set_lr(&mut self, lr: f32) {
        self.adam.lr = lr;
    }

    /// The base learning rate currently set on the optimizer.
    pub fn lr(&self) -> f32 {
        self.adam.lr
    }

    /// Set the decoupled (AdamW) weight-decay coefficient applied to weight
    /// matrices each step. `0.0` disables it.
    pub fn set_weight_decay(&mut self, wd: f32) {
        self.weight_decay = wd;
    }

    /// The decoupled weight-decay coefficient.
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Set the global-norm gradient-clipping threshold. `Some(max)` clips before
    /// each step; `None` disables.
    pub fn set_grad_clip(&mut self, max_norm: Option<f32>) {
        self.grad_clip = max_norm;
    }

    /// The global-norm gradient-clipping threshold, or `None` when clipping is off.
    pub fn grad_clip(&self) -> Option<f32> {
        self.grad_clip
    }

    /// Set the learning-rate schedule (warmup + decay). When `Some`, it overrides
    /// the Adam learning rate at every step using the internal step counter.
    pub fn set_lr_schedule(&mut self, schedule: Option<LrSchedule>) {
        self.lr_schedule = schedule;
    }

    /// The active learning-rate schedule, or `None` when the fixed rate is used.
    pub fn lr_schedule(&self) -> Option<LrSchedule> {
        self.lr_schedule
    }

    /// Set the FFN-hidden dropout probability used in training forward passes,
    /// in `[0, 1)`. `0.0` disables it; inference is always dropout-free.
    pub fn set_dropout(&mut self, p: f32) {
        self.dropout = p.clamp(0.0, 0.95);
    }

    /// The FFN-hidden dropout probability used in training forward passes.
    pub fn dropout(&self) -> f32 {
        self.dropout
    }

    /// Enable/disable int8 quantization-aware training (straight-through). When
    /// on, each step computes gradients at int8-snapped weights but updates the
    /// f32 masters, so the model is robust to int8 export.
    pub fn set_qat(&mut self, enabled: bool) {
        self.qat = enabled;
    }
}
