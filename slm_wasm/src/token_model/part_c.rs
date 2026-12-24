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
}
