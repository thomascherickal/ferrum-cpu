//! The KV-cached single-token forward pass.
use super::{KvCache, TransformerBlock};
use crate::error::{InferError, Result};
use crate::layer::Layer;
use crate::tensor::Tensor;

impl TransformerBlock {
    /// Incremental forward pass for one new token using a KV cache.
    ///
    /// `x` is the embedding of the newest position, shape [1, embedding_dim].
    /// The new K/V rows are appended to `cache` and the query attends over the
    /// whole cached prefix (causality holds automatically — only past
    /// positions are cached). Returns the block output for this position,
    /// shape [1, embedding_dim]. Produces the same values as a full
    /// `forward` over the sequence, but in O(T) per token instead of O(T²).
    ///
    /// Errors if the cache is full (`context_len` positions reached) — call
    /// `cache.clear()` and re-prime with a fresh context to continue.
    pub fn forward_with_cache(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let (rows, c) = x.matrix_dims()?;
        if rows != 1 || c != self.embedding_dim {
            return Err(InferError::DimMismatch(format!(
                "forward_with_cache expects [1,{}], got {:?}",
                self.embedding_dim, x.shape
            )));
        }
        if cache.dim != c {
            return Err(InferError::DimMismatch(format!(
                "KvCache dim {} ≠ block embedding_dim {}",
                cache.dim, c
            )));
        }
        if cache.is_full() {
            return Err(InferError::DimMismatch(format!(
                "KvCache full ({} positions): clear and re-prime to continue",
                cache.capacity
            )));
        }

        let norm1 = self.ln1.forward(x)?;
        let q = self.q_proj.forward(&norm1)?;
        let k = self.k_proj.forward(&norm1)?;
        let v = self.v_proj.forward(&norm1)?;
        cache.k.extend_from_slice(&k.data);
        cache.v.extend_from_slice(&v.data);
        cache.len += 1;

        let l = cache.len; // positions visible to the query (incl. itself)
        let heads = self.num_heads;
        let head_dim = c / heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; c];
        let mut scores = vec![0.0f32; l];
        for h in 0..heads {
            let hs = h * head_dim;
            // scores[j] = scale · q_h · k_h(j)
            for (j, s) in scores.iter_mut().enumerate() {
                let kb = j * c + hs;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q.data[hs + d] * cache.k[kb + d];
                }
                *s = dot * scale;
            }
            // softmax over the cached prefix
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            // out_h = Σ_j p_j · v_h(j)
            for (j, &s) in scores.iter().enumerate() {
                let p = s / sum;
                let vb = j * c + hs;
                for d in 0..head_dim {
                    attn_out[hs + d] += p * cache.v[vb + d];
                }
            }
        }

        let projected = self.out_proj.forward(&Tensor::matrix(1, c, attn_out)?)?;
        let x_attn: Vec<f32> = (0..c).map(|i| x.data[i] + projected.data[i]).collect();
        let x_attn = Tensor::matrix(1, c, x_attn)?;

        let norm2 = self.ln2.forward(&x_attn)?;
        let hidden = self.ffn1.forward(&norm2)?.map(crate::activation::gelu);
        let ff2 = self.ffn2.forward(&hidden)?;
        let out: Vec<f32> = (0..c).map(|i| x_attn.data[i] + ff2.data[i]).collect();
        Tensor::matrix(1, c, out)
    }
}
