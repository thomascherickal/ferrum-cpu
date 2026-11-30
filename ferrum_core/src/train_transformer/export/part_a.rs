use super::*;

impl TransformerNet {
    /// Export to an inference `Sequential`:
    /// `Embedding → blocks → LayerNorm → Linear → Softmax`.
    /// Serializes to GGUF v3 and is compatible with `TransformerSLMModel`.
    /// A copy holding only the weights (no gradients or Adam moments): enough
    /// to snap, mirror the tied head and export, never to train.
    pub(in super::super) fn weights_only(&self) -> Self {
        Self {
            vocab_size: self.vocab_size,
            context_len: self.context_len,
            embed_dim: self.embed_dim,
            num_heads: self.num_heads,
            tok_emb: self.tok_emb.weights_only(),
            pos_emb: self.pos_emb.weights_only(),
            blocks: self.blocks.iter().map(BlockT::weights_only).collect(),
            lnf_g: self.lnf_g.weights_only(),
            lnf_b: self.lnf_b.weights_only(),
            head_w: self.head_w.weights_only(),
            step_t: self.step_t,
            qat: self.qat,
            grad_clip: self.grad_clip,
            lr_schedule: self.lr_schedule,
            tie_weights: self.tie_weights,
            weight_decay: self.weight_decay,
            dropout: self.dropout,
            window_stride: self.window_stride,
            metrics: Default::default(),
            epoch_start: self.epoch_start,
            corpus_id: self.corpus_id.clone(),
            run_settings: self.run_settings,
        }
    }

    /// [`TransformerNet::to_inference`] for shipping: a QAT net is exported at
    /// its Q8_0-snapped values (what the training saw), so an int8 export
    /// changes nothing. Snaps a weights-only copy, leaving `self` (the
    /// full-precision masters) untouched, without cloning gradients or Adam
    /// state (4 B/param instead of 16).
    pub(crate) fn to_inference_snapped(&self) -> Result<Sequential> {
        if !self.qat {
            return self.to_inference();
        }
        let mut snapped = self.weights_only();
        snapped.fake_quantize_weights();
        snapped.to_inference()
    }
}
