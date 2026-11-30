use super::*;

impl TransformerNet {
    /// The active learning-rate schedule, or `None` when the fixed rate is used.
    pub fn lr_schedule(&self) -> Option<crate::optim::LrSchedule> {
        self.lr_schedule
    }

    /// The number of optimizer steps applied so far (the schedule's timestep).
    pub fn step_count(&self) -> u64 {
        self.step_t
    }

    /// Set the decoupled (AdamW) weight-decay coefficient applied to weight
    /// matrices each step (T7). `0.0` disables it.
    pub fn set_weight_decay(&mut self, weight_decay: f32) {
        self.weight_decay = weight_decay;
    }

    /// The decoupled (AdamW) weight-decay coefficient.
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Set the FFN-hidden dropout probability used in training forward passes
    /// (T7), in `[0, 1)`. `0.0` disables it; values are clamped to `< 1`.
    pub fn set_dropout(&mut self, p: f32) {
        self.dropout = p.clamp(0.0, 0.95);
    }

    /// The FFN-hidden dropout probability used in training forward passes.
    pub fn dropout(&self) -> f32 {
        self.dropout
    }

    /// Set the training-window stride (clamped to `1..=context_len`); see the
    /// field docs. Larger strides make an epoch proportionally cheaper.
    pub fn set_window_stride(&mut self, stride: usize) {
        self.window_stride = stride.clamp(1, self.context_len);
    }

    /// The training-window stride.
    pub fn window_stride(&self) -> usize {
        self.window_stride
    }

    /// FFN hidden width (read from the first block's first FFN layer).
    pub(super) fn hidden_dim(&self) -> usize {
        self.blocks[0].f1_b.data.numel()
    }

    /// Trainable parameters. A tied LM head shares the token embedding, so it
    /// is counted once.
    pub fn num_params(&self) -> usize {
        let head = if self.tie_weights {
            self.head_w.data.numel()
        } else {
            0
        };
        self.flat_len() - head
    }

    /// Length of the flat parameter/gradient vector: every tensor, a tied head
    /// included (its gradient is folded into the embedding's but still stored).
    pub(super) fn flat_len(&self) -> usize {
        let block = |b: &BlockT| -> usize {
            [
                &b.ln1_g, &b.ln1_b, &b.q_w, &b.q_b, &b.k_w, &b.k_b, &b.v_w, &b.v_b, &b.o_w, &b.o_b,
                &b.ln2_g, &b.ln2_b, &b.f1_w, &b.f1_b, &b.f2_w, &b.f2_b,
            ]
            .iter()
            .map(|p| p.data.numel())
            .sum()
        };
        self.tok_emb.data.numel()
            + self.pos_emb.data.numel()
            + self.blocks.iter().map(block).sum::<usize>()
            + self.lnf_g.data.numel()
            + self.lnf_b.data.numel()
            + self.head_w.data.numel()
    }
}
