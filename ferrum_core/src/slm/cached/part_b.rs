use super::*;

impl<'a> CachedTransformer<'a> {
    /// Build a driver if `model` contains at least one `TransformerBlock`.
    pub(in super::super) fn try_new(model: &'a Sequential) -> Option<Self> {
        let mut caches = Vec::new();
        let mut capacity = 0;
        for layer in model.layers() {
            if let Some(tb) = layer.as_any().downcast_ref::<TransformerBlock>() {
                capacity = tb.context_len();
                caches.push(KvCache::new(tb.context_len(), tb.embedding_dim()));
            }
        }
        if caches.is_empty() {
            None
        } else {
            Some(Self {
                model,
                caches,
                pos: 0,
                capacity,
            })
        }
    }

    /// Continue from caches saved by [`CachedTransformer::into_parts`] on the same model.
    pub(in super::super) fn resume(model: &'a Sequential, parts: CacheParts) -> Self {
        Self {
            model,
            caches: parts.caches,
            pos: parts.pos,
            capacity: parts.capacity,
        }
    }

    pub(in super::super) fn into_parts(self) -> CacheParts {
        CacheParts {
            caches: self.caches,
            pos: self.pos,
            capacity: self.capacity,
        }
    }

    pub(in super::super) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Drop all cached positions (start a fresh window at position 0).
    pub(super) fn reset(&mut self) {
        for c in &mut self.caches {
            c.clear();
        }
        self.pos = 0;
    }

    /// Feed one token through the cached path, returning the model's final
    /// softmax row — the next-token probability distribution. Walks the layer
    /// list exactly like a full forward, but routes the embedding through
    /// `embed_one(token, pos)` and each block through `forward_with_cache`.
    pub(in super::super) fn feed(&mut self, token: usize) -> Result<Vec<f32>> {
        #[cfg(test)]
        FEEDS.with(|f| f.set(f.get() + 1));
        let mut x: Option<Tensor> = None;
        let mut block_idx = 0usize;
        for layer in self.model.layers() {
            let any = layer.as_any();
            if let Some(emb) = any.downcast_ref::<Embedding>() {
                x = Some(emb.embed_one(token, self.pos)?);
            } else if let Some(tb) = any.downcast_ref::<TransformerBlock>() {
                let cur = x.ok_or_else(|| {
                    InferError::DimMismatch("Embedding must precede TransformerBlock".into())
                })?;
                x = Some(tb.forward_with_cache(&cur, &mut self.caches[block_idx])?);
                block_idx += 1;
            } else {
                let cur = x.ok_or_else(|| {
                    InferError::DimMismatch("model must start with an Embedding layer".into())
                })?;
                x = Some(layer.forward(&cur)?);
            }
        }
        self.pos += 1;
        let out = x.expect("model has layers");
        Ok(out.data)
    }

    /// Reset and feed `ids` (positions 0..ids.len()), returning the
    /// distribution after the last token. `ids.len()` must be ≤ `capacity`.
    pub(in super::super) fn prime(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.reset();
        let mut dist = Vec::new();
        for &t in ids {
            dist = self.feed(t)?;
        }
        Ok(dist)
    }
}
