use super::*;

impl TokenModel {
    pub(crate) fn new(bytes: &[u8]) -> Result<Self, String> {
        let (model, _norm, meta) = from_bytes(bytes).map_err(|e| e.to_string())?;
        if meta.task != TaskType::TransformerSLM {
            return Err("Expected TransformerSLM task type".to_string());
        }
        // Count transformer blocks, extract num_heads, and build one KV cache
        // per block for the incremental generation path.
        let mut num_blocks = 0usize;
        let mut num_heads = 4usize; // default
        let mut caches = Vec::new();
        for layer in model.layers() {
            if let Some(tb) = layer.as_any().downcast_ref::<TransformerBlock>() {
                if num_blocks == 0 {
                    num_heads = tb.num_heads();
                }
                num_blocks += 1;
                caches.push(KvCache::new(tb.context_len(), tb.embedding_dim()));
            }
        }
        Ok(Self {
            vocab_size: meta.output_dim,
            context_len: meta.input_dim,
            meta_json: meta.to_json(),
            model,
            num_heads,
            num_blocks,
            caches,
            cache_pos: 0,
        })
    }

    pub(crate) fn metadata(&self) -> String {
        self.meta_json.clone()
    }

    pub(crate) fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(crate) fn context_len(&self) -> usize {
        self.context_len
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.num_blocks
    }

    /// Next-token probabilities for exactly `context_len` token ids (as f32).
    pub(crate) fn predict_next(&self, context: &[f32]) -> Result<Vec<f32>, String> {
        if context.len() != self.context_len {
            return Err(format!(
                "Context must have exactly {} elements, got {}",
                self.context_len,
                context.len()
            ));
        }
        // `context` has exactly `context_len` entries, so this shape is valid by construction.
        let input = Tensor {
            shape: vec![1, self.context_len],
            data: context.to_vec(),
        };
        let out = self.model.forward(&input).map_err(|e| e.to_string())?;
        // The last row (the final `cols` values) is the next-token prediction.
        let cols = out.shape.last().copied().unwrap_or(1).max(1);
        Ok(out.data[out.data.len().saturating_sub(cols)..].to_vec())
    }

    /// Reset the KV caches, feed `context`, return the distribution after its last token.
    pub(crate) fn prime(&mut self, context: &[f32]) -> Result<Vec<f32>, String> {
        if context.is_empty() || context.len() > self.context_len {
            return Err(format!(
                "Context must have 1..={} tokens, got {}",
                self.context_len,
                context.len()
            ));
        }
        for c in &mut self.caches {
            c.clear();
        }
        self.cache_pos = 0;
        let mut probs = Vec::new();
        for &tok in context {
            // `as usize` saturates: a negative or NaN id would silently become token 0.
            let id = tok.round();
            if id.is_nan() || id < 0.0 {
                return Err(format!("Token id {tok} is not a non-negative number"));
            }
            probs = self.feed_token(id as usize)?;
        }
        Ok(probs)
    }
}
