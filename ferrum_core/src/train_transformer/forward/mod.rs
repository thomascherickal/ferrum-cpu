//! Forward passes: plain inference-style and the caching training forward.
use crate::error::{InferError, Result};
use crate::ops;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::train_transformer::block::BlockCache;
use crate::train_transformer::kernels::ln_fwd;
use crate::train_transformer::TransformerNet;

/// Opaque record of one forward pass, consumed by `backward`.
pub struct FwdCache {
    pub(super) tokens: Vec<usize>,
    pub(super) batch: usize,
    pub(super) blocks: Vec<BlockCache>,
    pub(super) xhat_f: Tensor,
    pub(super) inv_std_f: Vec<f32>,
    pub(super) norm_f: Tensor, // input to the LM head
}

mod block;
mod embed;

impl TransformerNet {
    /// Forward pass over `tokens` (length must be a multiple of `context_len`;
    /// each `context_len` chunk is one sequence in the batch). Returns logits
    /// of shape [B·T, vocab] plus the activation cache for `backward`.
    ///
    /// Dropout-free — equivalent to [`TransformerNet::forward_train`] with
    /// `dropout = 0`. Used by inference, evaluation, and gradient checks.
    pub fn forward(&self, tokens: &[usize]) -> Result<(Tensor, FwdCache)> {
        self.forward_train(tokens, 0.0, 0)
    }

    /// Forward pass with optional FFN-hidden dropout (T7). When `dropout > 0`,
    /// each block's post-GELU hidden activations are inverted-dropout masked
    /// using a local generator seeded by `seed` (so the masks are deterministic
    /// for a given seed and a worker can reproduce them in `backward` from the
    /// cache). `dropout = 0` is the plain, deterministic forward.
    pub fn forward_train(
        &self,
        tokens: &[usize],
        dropout: f32,
        seed: u64,
    ) -> Result<(Tensor, FwdCache)> {
        let t = self.context_len;
        if tokens.is_empty() || !tokens.len().is_multiple_of(t) {
            return Err(InferError::DimMismatch(format!(
                "token count {} must be a non-zero multiple of context_len {t}",
                tokens.len()
            )));
        }
        let batch = tokens.len() / t;
        let dropout = dropout.clamp(0.0, 0.95);
        let mut drng = Rng::from_state(seed | 1); // local mask generator

        let mut cur = self.embed(tokens)?;
        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (out, cache) = self.block_fwd(blk, cur, (batch, t), dropout, &mut drng)?;
            cur = out;
            block_caches.push(cache);
        }

        let (norm_f, xhat_f, inv_std_f) = ln_fwd(&cur, &self.lnf_g.data, &self.lnf_b.data)?;
        // LM head has no bias (GPT-2 / llama.cpp graph).
        let logits = ops::matmul(&norm_f, &self.head_w.data)?;

        Ok((
            logits,
            FwdCache {
                tokens: tokens.to_vec(),
                batch,
                blocks: block_caches,
                xhat_f,
                inv_std_f,
                norm_f,
            },
        ))
    }
}

#[cfg(test)]
mod tests;
