use super::*;

impl GenerativeSLM {
    /// Construct an inference [`GenerativeSLM`] from a trained transformer net
    /// and its tokenization (shared by the plain and validation-aware trainers).
    pub(in super::super) fn build_transformer_slm(
        net: &TransformerNet,
        tc: &LmTokens,
    ) -> Result<Self> {
        let model_vocab = tc.vocab_size;
        let context_len = net.context_len();
        // QAT: ship exactly the Q8_0 values the training saw, so an int8 export
        // changes nothing (snapped on a weights-only copy, see `to_inference_snapped`).
        let model = net.to_inference_snapped()?;
        let meta = ModelMetadata {
            dataset_name: "GenerativeSLM Transformer".into(),
            task: TaskType::TransformerSLM,
            feature_names: (0..context_len).map(|i| format!("c_{i}")).collect(),
            feature_ranges: vec![[0.0, model_vocab as f32]; context_len],
            class_names: tc.class_names.clone(),
            target_name: "next_char".into(),
            target_range: [0.0, model_vocab as f32],
            input_dim: context_len,
            output_dim: model_vocab,
            tokenizer_state: tc.tokenizer_state.clone(),
        };
        let norm = Normalizer {
            means: vec![],
            stds: vec![],
        };
        Ok(Self {
            model,
            norm,
            meta,
            tokenizer: TokenizerCache::default(),
        })
    }

    /// [`GenerativeSLM::train_transformer_with_callback`] driven by a
    /// [`TransformerConfig`]. Training is int8 quantization-aware (QAT).
    pub fn train_transformer_config<F>(
        corpus: &str,
        cfg: &TransformerConfig,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        Self::train_transformer_inner(corpus, cfg, 1, rng, &mut progress_callback)
    }

    /// Data-parallel [`GenerativeSLM::train_transformer_config`]: trains with
    /// `threads` worker threads (`0` = auto-detect via [`crate::num_threads`],
    /// `1` = serial). Training stays int8 quantization-aware (QAT) and the
    /// result is reproducible for a fixed `threads` value.
    pub fn train_transformer_config_threaded<F>(
        corpus: &str,
        cfg: &TransformerConfig,
        threads: usize,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        let threads = if threads == 0 {
            crate::parallel::num_threads()
        } else {
            threads
        };
        Self::train_transformer_inner(corpus, cfg, threads, rng, &mut progress_callback)
    }
}
