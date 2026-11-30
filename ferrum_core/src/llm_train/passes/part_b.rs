use super::*;

/// Backprop `d_logits` through the whole model, **accumulating** into `g` (the
/// embedding scatter and every dW/db/dnorm are `+=`), so summing across a
/// minibatch is just repeated calls into the same buffer.
pub(in super::super) fn backward_into(
    model: &LlamaModel,
    cache: &FwdCache,
    d_logits: &[f32],
    tokens: &[usize],
    g: &mut Buffers,
) -> Result<()> {
    let cfg = &model.cfg;
    let (seq, dim) = (tokens.len(), cfg.model_dim);

    let d_xn = if model.tied_head {
        // ponytail: a vocab*dim scratch per call; fold in place if profiling asks.
        let mut head = LinBuf::zeros(&model.lm_head);
        let d_xn = lin_backward(&model.lm_head, &cache.xn, d_logits, seq, &mut head);
        // Head gradient [dim, vocab] accumulates into the shared embedding [vocab, dim].
        for d in 0..dim {
            for v in 0..cfg.vocab_size {
                g.tok_emb[v * dim + d] += head.w[d * cfg.vocab_size + v];
            }
        }
        d_xn
    } else {
        lin_backward(&model.lm_head, &cache.xn, d_logits, seq, &mut g.lm_head)
    };

    let mut d_x = vec![0.0f32; seq * dim];
    for t in 0..seq {
        let s = t * dim;
        let dxr = rmsnorm_backward_row(
            &d_xn[s..s + dim],
            &cache.xfinal[s..s + dim],
            &model.final_norm.weight,
            cache.nf_inv[t],
            &mut g.final_norm,
        );
        d_x[s..s + dim].copy_from_slice(&dxr);
    }

    for bi in (0..model.blocks.len()).rev() {
        d_x = block_backward(
            cfg,
            &model.blocks[bi],
            &cache.blocks[bi],
            &d_x,
            seq,
            &mut g.blocks[bi],
        );
    }

    for (t, &tok) in tokens.iter().enumerate() {
        let s = t * dim;
        for d in 0..dim {
            g.tok_emb[tok * dim + d] += d_x[s + d];
        }
    }
    Ok(())
}

/// Pure forward+backward over one sequence against the (read-only) model,
/// returning `(loss, flat-gradients)` in canonical order. Used by both the
/// serial accumulator and the data-parallel workers.
pub(in super::super) fn seq_grad_flat(
    model: &LlamaModel,
    tokens: &[usize],
    dropout: f32,
    seed: u64,
) -> Result<(f32, Vec<f32>)> {
    let cache = forward_train(model, tokens, dropout, seed)?;
    let (loss, d_logits) = cross_entropy(&cache.logits, tokens, model.cfg.vocab_size);
    check_loss_finite(loss)?;
    let mut g = Buffers::zeros(model);
    backward_into(model, &cache, &d_logits, tokens, &mut g)?;
    Ok((loss, g.to_flat()))
}
