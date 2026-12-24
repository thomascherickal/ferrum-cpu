use super::*;

impl LlamaModel {
    /// Use `scaling` for RoPE in inference and fine-tuning alike (the config and
    /// every block's attention). Factors that do not fit `rope_dim` are refused.
    pub fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<()> {
        scaling.check(self.cfg.rope_dim)?;
        for b in &mut self.blocks {
            b.attn.rope_scaling = scaling.clone();
        }
        self.cfg.rope_scaling = scaling;
        Ok(())
    }

    /// Re-derive a tied head from `tok_emb` (no-op for an untied model).
    pub fn sync_tied_head(&mut self) {
        if self.tied_head {
            let (v, d) = (self.cfg.vocab_size, self.cfg.model_dim);
            self.lm_head.weight.data = crate::gguf::transpose_2d(&self.tok_emb, v, d);
        }
    }

    /// The `[model_dim]` embedding of `token`.
    pub(super) fn embed(&self, token: usize) -> Result<Vec<f32>> {
        let d = self.cfg.model_dim;
        if token >= self.cfg.vocab_size {
            return Err(InferError::DimMismatch(format!(
                "token {token} ≥ vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        Ok(self.tok_emb[token * d..(token + 1) * d].to_vec())
    }

    /// Final hidden state → vocabulary logits (`[vocab]`).
    pub(super) fn head(&self, h: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.model_dim;
        let mut normed = vec![0.0f32; d];
        self.final_norm.forward_row(h, &mut normed);
        Ok(self.lm_head.forward(&Tensor::matrix(1, d, normed)?)?.data)
    }

    /// Feed one token at `cache.pos` through every block (KV-cached), returning
    /// next-token logits and advancing the cache position. This is the
    /// O(context)/token decode path.
    pub fn forward_one(&self, token: usize, cache: &mut LlamaCache) -> Result<Vec<f32>> {
        if cache.layers.len() != self.blocks.len() {
            return Err(InferError::DimMismatch(format!(
                "cache has {} layers, model has {}",
                cache.layers.len(),
                self.blocks.len()
            )));
        }
        let pos = cache.pos;
        let mut x = self.embed(token)?;
        for (li, block) in self.blocks.iter().enumerate() {
            x = block.forward_one(&x, pos, &mut cache.layers[li])?;
        }
        cache.pos += 1;
        self.head(&x)
    }

    /// Full-sequence forward over `tokens`, returning `[seq, vocab]` logits.
    /// Independent of the cached path (used for scoring and as its cross-check).
    pub fn forward_tokens(&self, tokens: &[usize]) -> Result<Tensor> {
        let seq = tokens.len();
        let d = self.cfg.model_dim;
        let mut x = vec![0.0f32; seq * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.embed(tok)?);
        }
        let mut h = Tensor::matrix(seq, d, x)?;
        for block in &self.blocks {
            h = block.forward_full(&h)?;
        }
        let normed = self.final_norm.forward(&h)?;
        self.lm_head.forward(&normed)
    }

    /// Primes the cache with `prompt`, then samples up to `max_new` tokens
    /// (stopping once a token in `stops` is produced) using the full
    /// [`SamplingParams`] sampler — repetition penalty, temperature, top-k, and
    /// top-p (see `sample_with_params`). Returns the newly generated token
    /// IDs (excluding the prompt). Generation also stops when the model's
    /// context window is full; a prompt that already fills it is an error.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        params: &SamplingParams,
        stops: &[usize],
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        self.generate_cancellable(prompt, max_new, params, stops, rng, &|| false)
    }
}
