use super::*;

impl GenerativeSLM {
    /// [`GenerativeSLM::train_transformer_tokens_validated`] without the callback's type
    /// parameter: one compiled copy of the logic.
    pub(super) fn train_tokens_validated_dyn(
        tokens: &mut TokenFile,
        tok: &ByteBpeTokenizer,
        cfg: &TransformerConfig,
        threads: usize,
        val: &ValidationConfig,
        rng: &mut Rng,
        progress_callback: &mut dyn FnMut(&ValidationProgress),
    ) -> Result<Self> {
        if !(val.val_fraction > 0.0 && val.val_fraction < 1.0) {
            return Err(InferError::DimMismatch(
                "val_fraction must be in the open interval (0, 1)".into(),
            ));
        }
        let tc = describe(tokens, tok, cfg.context_len)?;
        let total = tokens.len();
        let val_n = (((total as f32) * val.val_fraction).round() as usize).clamp(1, total - 1);
        let split = total - val_n;
        if split < cfg.context_len + 1 {
            return Err(InferError::DimMismatch(format!(
                "after holding out {val_n} validation tokens only {split} remain, fewer than the \
                 context window needs; lower --val"
            )));
        }
        let mut val_ids: Vec<usize> = Vec::with_capacity(val_n);
        let mut chunk = Vec::new();
        for start in (split..total).step_by(1 << 16) {
            tokens.read_window(start, (1 << 16).min(total - start), &mut chunk)?;
            val_ids.extend(chunk.iter().map(|&i| i as usize));
        }
        vprintln!(
            "[slm::train_tokens_validated] train={split} tokens, val={val_n} tokens, vocab={}, patience={}",
            tc.vocab_size,
            val.patience
        );
        let mut head = Prefix {
            inner: tokens,
            len: split,
        };
        Self::validated_loop(
            &tc,
            &mut head,
            cfg,
            resolve_threads(threads),
            val,
            rng,
            &|c| c.evaluate_ids(&val_ids),
            progress_callback,
        )
    }
}
