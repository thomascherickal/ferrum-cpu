use super::*;

impl TransformerNet {
    /// Parameter count of a net with these dims, or an error when it is
    /// overflowing, or above [`TransformerNet::MAX_PARAMS`] / the block cap.
    /// Runs before anything is allocated.
    pub fn check_size(
        vocab: usize,
        ctx: usize,
        embed: usize,
        hidden: usize,
        blocks: usize,
    ) -> Result<usize> {
        let too_big = || {
            InferError::DimMismatch(format!(
                "model too large: vocab {vocab}, context {ctx}, embed {embed}, hidden {hidden}, \
                 blocks {blocks} exceed {} parameters / {} blocks",
                Self::MAX_PARAMS,
                Self::MAX_BLOCKS
            ))
        };
        if blocks > Self::MAX_BLOCKS {
            return Err(too_big());
        }
        let lens = Self::param_lens(vocab, ctx, embed, hidden, blocks).ok_or_else(too_big)?;
        lens.iter()
            .try_fold(0usize, |a, &n| a.checked_add(n))
            .filter(|&n| n <= Self::MAX_PARAMS)
            .ok_or_else(too_big)
    }

    /// Element count of every parameter, in `params_all` order; `None` on
    /// overflow. Allocates `5 + 16·blocks` entries, so callers bound `blocks`
    /// first.
    pub(in super::super) fn param_lens(
        vocab: usize,
        ctx: usize,
        embed: usize,
        hidden: usize,
        blocks: usize,
    ) -> Option<Vec<usize>> {
        let (e, h) = (embed, hidden);
        let sq = e.checked_mul(e)?;
        let eh = e.checked_mul(h)?;
        let block = [e, e, sq, e, sq, e, sq, e, sq, e, e, e, eh, h, eh, e];
        debug_assert_eq!(block.len(), Self::BLOCK_PARAMS);
        let ev = vocab.checked_mul(e)?; // token embedding / LM head
        let mut lens = vec![ev, ctx.checked_mul(e)?]; // + positions
        for _ in 0..blocks {
            lens.extend(block);
        }
        lens.extend([e, e, ev]); // final LayerNorm scale + shift, head
        Some(lens)
    }
}
