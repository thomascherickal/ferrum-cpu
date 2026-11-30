use super::*;

pub(in super::super) fn block_backward(
    cfg: &LlamaConfig,
    block: &LlamaBlock,
    bc: &BlockCache,
    d_out: &[f32],
    seq: usize,
    g: &mut BlockBuf,
) -> Vec<f32> {
    let dim = cfg.model_dim;
    // out = h + ffn(rmsnorm2(h)); d_f = d_out (residual to h handled below).
    let d_n2 = ffn_backward(cfg, &block.ffn, &bc.ffn, d_out, seq, g);
    let mut d_h = d_out.to_vec();
    for t in 0..seq {
        let s = t * dim;
        let dxr = rmsnorm_backward_row(
            &d_n2[s..s + dim],
            &bc.h[s..s + dim],
            &block.ffn_norm.weight,
            bc.n2_inv[t],
            &mut g.ffn_norm,
        );
        for d in 0..dim {
            d_h[s + d] += dxr[d];
        }
    }
    // h = x + attn(rmsnorm1(x)); d_o = d_h (residual to x handled below).
    let d_n1 = attn_backward(cfg, &block.attn, &bc.attn, &d_h, seq, g);
    let mut d_x = d_h.clone();
    for t in 0..seq {
        let s = t * dim;
        let dxr = rmsnorm_backward_row(
            &d_n1[s..s + dim],
            &bc.x[s..s + dim],
            &block.attn_norm.weight,
            bc.n1_inv[t],
            &mut g.attn_norm,
        );
        for d in 0..dim {
            d_x[s + d] += dxr[d];
        }
    }
    d_x
}
