use super::*;

pub(in super::super) fn attn_forward(
    cfg: &LlamaConfig,
    attn: &Attention,
    xn: &[f32],
    seq: usize,
) -> AttnCache {
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let (q_dim, kv_dim, group) = (nh * hd, nkv * hd, nh / nkv);
    let scale = 1.0 / (hd as f32).sqrt();

    let mut q = lin_forward(&attn.wq, xn, seq);
    let mut k = lin_forward(&attn.wk, xn, seq);
    let v = lin_forward(&attn.wv, xn, seq);
    for t in 0..seq {
        rope_apply(
            &mut q[t * q_dim..t * q_dim + q_dim],
            nh,
            hd,
            cfg.rope_dim,
            t,
            cfg.rope_base,
            cfg.rope_type,
            &cfg.rope_scaling,
            false,
        );
        rope_apply(
            &mut k[t * kv_dim..t * kv_dim + kv_dim],
            nkv,
            hd,
            cfg.rope_dim,
            t,
            cfg.rope_base,
            cfg.rope_type,
            &cfg.rope_scaling,
            false,
        );
    }

    let mut ctx = vec![0.0f32; seq * q_dim];
    let mut probs: Vec<Vec<f32>> = vec![Vec::new(); seq * nh];
    for t in 0..seq {
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[t * q_dim + h * hd..t * q_dim + h * hd + hd];
            let mut sc = vec![0.0f32; t + 1];
            for (j, scj) in sc.iter_mut().enumerate() {
                let kj = &k[j * kv_dim + kvh * hd..j * kv_dim + kvh * hd + hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * kj[d];
                }
                *scj = dot * scale;
            }
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in sc.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            for s in sc.iter_mut() {
                *s /= sum;
            }
            let oh = &mut ctx[t * q_dim + h * hd..t * q_dim + h * hd + hd];
            for (j, &p) in sc.iter().enumerate() {
                let vj = &v[j * kv_dim + kvh * hd..j * kv_dim + kvh * hd + hd];
                for d in 0..hd {
                    oh[d] += p * vj[d];
                }
            }
            probs[t * nh + h] = sc;
        }
    }
    AttnCache {
        xn: xn.to_vec(),
        q,
        k,
        v,
        ctx,
        probs,
    }
}

/// Returns the attention sublayer output `o = wo(ctx)` for the cache.
pub(in super::super) fn attn_output(attn: &Attention, c: &AttnCache, seq: usize) -> Vec<f32> {
    lin_forward(&attn.wo, &c.ctx, seq)
}
