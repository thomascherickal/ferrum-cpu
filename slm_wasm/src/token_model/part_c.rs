use super::*;

impl TokenModel {
    /// One token through the KV-cached path; needs a prior `prime`.
    pub(crate) fn predict_next_cached(&mut self, token_id: usize) -> Result<Vec<f32>, String> {
        if self.cache_pos == 0 {
            return Err("Call prime(context) before predict_next_cached".to_string());
        }
        self.feed_token(token_id)
    }

    pub(crate) fn cached_len(&self) -> usize {
        self.cache_pos
    }

    pub(super) fn feed_token(&mut self, token: usize) -> Result<Vec<f32>, String> {
        let js = |e: ferrum_core::InferError| e.to_string();
        let mut x: Option<Tensor> = None;
        let mut block_idx = 0usize;
        for layer in self.model.layers() {
            let any = layer.as_any();
            if let Some(emb) = any.downcast_ref::<Embedding>() {
                x = Some(emb.embed_one(token, self.cache_pos).map_err(js)?);
            } else if let Some(tb) = any.downcast_ref::<TransformerBlock>() {
                let cur =
                    x.ok_or_else(|| "model has no Embedding before TransformerBlock".to_string())?;
                x = Some(
                    tb.forward_with_cache(&cur, &mut self.caches[block_idx])
                        .map_err(js)?,
                );
                block_idx += 1;
            } else {
                let cur =
                    x.ok_or_else(|| "model must start with an Embedding layer".to_string())?;
                x = Some(layer.forward(&cur).map_err(js)?);
            }
        }
        self.cache_pos += 1;
        x.map(|t| t.data).ok_or_else(|| "empty model".to_string())
    }

    /// Flat `[num_heads x T x T]` attention weights of the last block's last forward pass.
    pub(crate) fn get_last_attention_weights(&self) -> Vec<f32> {
        self.model
            .layers()
            .iter()
            .rev()
            .find_map(|l| l.as_any().downcast_ref::<TransformerBlock>())
            .map(|tb| tb.last_attention.borrow().clone())
            .unwrap_or_default()
    }

    /// Temperature-scaled draw from `probs`; `random_value` in `[0, 1]`. Empty input gives 0.
    /// `r < cumsum` (not `<=`) so a zero-mass leading entry is never picked at `r == 0`.
    pub(crate) fn sample_from_probs(
        &self,
        probs: &[f32],
        temperature: f32,
        random_value: f32,
    ) -> usize {
        let scaled: Vec<f32> = probs
            .iter()
            .map(|&p| (p.ln() / temperature.max(0.01)).exp())
            .collect();
        let sum: f32 = scaled.iter().sum();
        let r = random_value.clamp(0.0, 1.0 - 1e-7);
        let mut cumsum = 0.0f32;
        for (i, &v) in scaled.iter().enumerate() {
            cumsum += v / sum;
            if r < cumsum {
                return i;
            }
        }
        scaled.len().saturating_sub(1)
    }

    /// Shannon entropy (0 = certain, ln(V) = uniform).
    pub(crate) fn entropy(&self, probs: &[f32]) -> f32 {
        probs
            .iter()
            .filter(|&&p| p > 1e-10)
            .map(|&p| -p * p.ln())
            .sum()
    }

    /// The top-k token indices, most probable first.
    pub(crate) fn top_k_indices(&self, probs: &[f32], k: usize) -> Vec<usize> {
        let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.iter().take(k).map(|&(i, _)| i).collect()
    }
}
