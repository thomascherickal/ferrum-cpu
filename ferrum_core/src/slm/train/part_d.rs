use super::*;

impl GenerativeSLM {
    /// [`GenerativeSLM::train_transformer_config_validated`] without the callback's type
    /// parameter: one compiled copy of the logic.
    pub(super) fn train_validated_dyn(
        corpus: &str,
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
        let threads = if threads == 0 {
            crate::parallel::num_threads()
        } else {
            threads
        };

        // Split the corpus by character: head = train, tail = validation.
        let chars: Vec<char> = corpus.chars().collect();
        let total = chars.len();
        let val_chars = ((total as f32) * val.val_fraction).round() as usize;
        let val_chars = val_chars.clamp(1, total.saturating_sub(1));
        let split = total - val_chars;
        let train_text: String = chars[..split].iter().collect();
        let val_text: String = chars[split..].iter().collect();

        let tc = tokenize_for_lm_cfg(&train_text, cfg)?;
        vprintln!(
            "[slm::train_validated] train={} chars, val={} chars, vocab={}, patience={}",
            train_text.chars().count(),
            val_text.chars().count(),
            tc.vocab_size,
            val.patience
        );

        let mut source = tc.tokens.as_slice();
        Self::validated_loop(
            &tc,
            &mut source,
            cfg,
            threads,
            val,
            rng,
            &|c| c.evaluate(&val_text),
            progress_callback,
        )
    }
}
