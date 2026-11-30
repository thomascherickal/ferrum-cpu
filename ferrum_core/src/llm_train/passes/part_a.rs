use super::*;

/// Forward pass over `tokens`, returning the activation cache. With `dropout > 0`
/// each block's SwiGLU hidden is inverted-dropout masked from a `seed`-derived
/// generator (per-block offset) so it is reproducible in backward.
pub(in super::super) fn forward_train(
    model: &LlamaModel,
    tokens: &[usize],
    dropout: f32,
    seed: u64,
) -> Result<FwdCache> {
    let cfg = &model.cfg;
    let (seq, dim) = (tokens.len(), cfg.model_dim);
    let mut x = vec![0.0f32; seq * dim];
    for (t, &tok) in tokens.iter().enumerate() {
        if tok >= cfg.vocab_size {
            return Err(InferError::DimMismatch(format!(
                "token {tok} ≥ vocab {}",
                cfg.vocab_size
            )));
        }
        x[t * dim..(t + 1) * dim].copy_from_slice(&model.tok_emb[tok * dim..(tok + 1) * dim]);
    }

    let mut blocks = Vec::with_capacity(model.blocks.len());
    for (bi, block) in model.blocks.iter().enumerate() {
        let mut n1 = vec![0.0f32; seq * dim];
        let mut n1_inv = vec![0.0f32; seq];
        // `t` derives the row offset (for x/n1 slices) and indexes n1_inv.
        #[allow(clippy::needless_range_loop)]
        for t in 0..seq {
            let s = t * dim;
            let (y, inv) =
                rmsnorm_forward_row(&x[s..s + dim], &block.attn_norm.weight, cfg.norm_eps);
            n1[s..s + dim].copy_from_slice(&y);
            n1_inv[t] = inv;
        }
        let attn = attn_forward(cfg, &block.attn, &n1, seq);
        let o = attn_output(&block.attn, &attn, seq);
        let h: Vec<f32> = (0..seq * dim).map(|i| x[i] + o[i]).collect();

        let mut n2 = vec![0.0f32; seq * dim];
        let mut n2_inv = vec![0.0f32; seq];
        #[allow(clippy::needless_range_loop)] // see the n1 loop above
        for t in 0..seq {
            let s = t * dim;
            let (y, inv) =
                rmsnorm_forward_row(&h[s..s + dim], &block.ffn_norm.weight, cfg.norm_eps);
            n2[s..s + dim].copy_from_slice(&y);
            n2_inv[t] = inv;
        }
        let blk_seed = seed.wrapping_add(bi as u64 + 1);
        let ffn = ffn_forward(cfg, &block.ffn, &n2, seq, dropout, blk_seed);
        let f = ffn_output(&block.ffn, &ffn, seq);
        let out: Vec<f32> = (0..seq * dim).map(|i| h[i] + f[i]).collect();

        blocks.push(BlockCache {
            x: x.clone(),
            n1_inv,
            attn,
            h,
            n2_inv,
            ffn,
        });
        x = out;
    }

    let xfinal = x.clone();
    let mut xn = vec![0.0f32; seq * dim];
    let mut nf_inv = vec![0.0f32; seq];
    #[allow(clippy::needless_range_loop)] // `t` derives the row offset and indexes nf_inv
    for t in 0..seq {
        let s = t * dim;
        let (y, inv) =
            rmsnorm_forward_row(&xfinal[s..s + dim], &model.final_norm.weight, cfg.norm_eps);
        xn[s..s + dim].copy_from_slice(&y);
        nf_inv[t] = inv;
    }
    let logits = lin_forward(&model.lm_head, &xn, seq);
    Ok(FwdCache {
        blocks,
        xfinal,
        nf_inv,
        xn,
        logits,
    })
}
