use super::*;

impl LlamaModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_inner(
        &self,
        prompt: &[usize],
        max_new: usize,
        params: &SamplingParams,
        stops: &[usize],
        rng: &mut Rng,
        cancelled: &dyn Fn() -> bool,
        stop_after: &mut dyn FnMut(&[usize]) -> bool,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(InferError::DimMismatch("prompt must be non-empty".into()));
        }
        let cancelled = || cancelled() || params.is_cancelled();
        // The KV cache grows with every token, so the declared context window
        // bounds both the prompt and the generation (like llama.cpp's n_ctx);
        // otherwise a huge `max_new` would only end when memory does.
        let ctx = self.cfg.context_len;
        if prompt.len() >= ctx {
            return Err(InferError::DimMismatch(format!(
                "prompt of {} tokens does not fit the model's {ctx}-token context window",
                prompt.len()
            )));
        }
        let max_new = max_new.min(ctx - prompt.len());
        let mut cache = LlamaCache::new(self.blocks.len());
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        for &tok in prompt {
            if cancelled() {
                return Ok(Vec::new());
            }
            logits = self.forward_one(tok, &mut cache)?;
        }
        let mut out = Vec::new();
        let mut recent: Vec<usize> = prompt.to_vec();
        for _ in 0..max_new {
            if cancelled() {
                break;
            }
            let next = sample_with_params(&logits, params, &recent, rng);
            out.push(next);
            if stops.contains(&next) || stop_after(&out) {
                break;
            }
            recent.push(next);
            logits = self.forward_one(next, &mut cache)?;
        }
        Ok(out)
    }

    /// Serialize this model to a GGUF file, carrying `source`'s hyperparameters
    /// and tokenizer forward. See [`crate::gguf_write::write_llama_gguf`].
    pub fn write_gguf(
        &self,
        source: &crate::gguf::Gguf,
        quant: crate::gguf_write::GgufQuant,
        path: &str,
    ) -> Result<()> {
        crate::gguf_write::write_llama_gguf(self, source, quant, path)
    }
}
