use super::*;

impl TransformerNet {
    /// Parameter tensors per transformer block (`BlockT::params`).
    pub(in super::super) const BLOCK_PARAMS: usize = 16;

    /// Estimated peak bytes of training with `batch` sequences per step
    /// (clamped to `windows`, the sequences an epoch has) on `shards` threads:
    /// weights + gradients + both Adam moments (16 B/param), 8 B/param for
    /// every extra shard's net clone and gradient, and the forward cache plus
    /// its gradient (about twice the cached floats) for every position of the
    /// batch. Saturating, so absurd inputs give `usize::MAX`, not a wrap.
    pub fn train_peak_bytes(&self, windows: usize, batch: usize, shards: usize) -> usize {
        let hidden = self.blocks.first().map_or(0, |b| b.f1_w.data.shape[1]);
        Self::peak_bytes(
            self.num_params(),
            [self.vocab_size, self.context_len, self.embed_dim, hidden],
            [self.num_heads, self.blocks.len()],
            [windows, batch, shards],
        )
    }

    /// [`TransformerNet::train_peak_bytes`] for a net that does not exist yet:
    /// the same estimate from the dimensions alone (what the training loop will
    /// check), so a UI can warn before anything is allocated. Errors exactly
    /// when [`TransformerNet::check_size`] does.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_train_peak_bytes(
        vocab: usize,
        ctx: usize,
        embed: usize,
        heads: usize,
        hidden: usize,
        blocks: usize,
        windows: usize,
        batch: usize,
        shards: usize,
    ) -> Result<usize> {
        let params = Self::check_size(vocab, ctx, embed, hidden, blocks)?;
        Ok(Self::peak_bytes(
            params,
            [vocab, ctx, embed, hidden],
            [heads, blocks],
            [windows, batch, shards],
        ))
    }

    /// Shared arithmetic: `dims` = `[vocab, context, embed, hidden]`,
    /// `arch` = `[heads, blocks]`, `run` = `[windows, batch, shards]`.
    pub(super) fn peak_bytes(
        params: usize,
        dims: [usize; 4],
        arch: [usize; 2],
        run: [usize; 3],
    ) -> usize {
        let [v, t, e, hidden] = dims;
        let [heads, blocks] = arch;
        let [windows, batch, shards] = run;
        // Floats cached per position: embedding output, per block (LN, q/k/v,
        // attention probabilities over the context, context, projections,
        // residuals, FFN in/out), final LN, and logits + softmax + their gradient.
        let per_block = e
            .saturating_mul(10)
            .saturating_add(hidden.saturating_mul(2))
            .saturating_add(heads.saturating_mul(t));
        let per_pos = per_block
            .saturating_mul(blocks)
            .saturating_add(v.saturating_mul(3))
            .saturating_add(e.saturating_mul(2));
        let positions = batch.min(windows.max(1)).saturating_mul(t);
        let act = positions.saturating_mul(per_pos).saturating_mul(8); // x2 cache+grad, 4 B each
        params
            .saturating_mul(16)
            .saturating_add(
                params
                    .saturating_mul(8)
                    .saturating_mul(shards.saturating_sub(1)),
            )
            .saturating_add(act)
    }

    /// Largest trainable model: 2^29 parameters (2 GiB of f32 weights, ~8.6 GB
    /// with gradients and both Adam moments) and 4096 blocks. This is an SLM
    /// trainer; the cap turns an absurd `--embed` / `--blocks` into an error
    /// instead of an allocation abort.
    pub const MAX_PARAMS: usize = 1 << 29;

    pub(super) const MAX_BLOCKS: usize = 4096;
}
