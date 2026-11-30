use super::*;

pub(super) fn attn_backward(
    cfg: &LlamaConfig,
    attn: &Attention,
    c: &AttnCache,
    d_o: &[f32],
    seq: usize,
    g: &mut BlockBuf,
) -> Vec<f32> {
    let (nh, nkv, hd, dim) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.model_dim);
    let (q_dim, kv_dim, group) = (nh * hd, nkv * hd, nh / nkv);
    let scale = 1.0 / (hd as f32).sqrt();

    let d_ctx = lin_backward(&attn.wo, &c.ctx, d_o, seq, &mut g.wo);
    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * kv_dim];
    let mut dv = vec![0.0f32; seq * kv_dim];

    for t in 0..seq {
        for h in 0..nh {
            let kvh = h / group;
            let p = &c.probs[t * nh + h];
            let dctx = &d_ctx[t * q_dim + h * hd..t * q_dim + h * hd + hd];
            // dp_j = dctx · v_j ; dv_j += p_j · dctx
            let mut dp = vec![0.0f32; t + 1];
            for (j, dpj) in dp.iter_mut().enumerate() {
                let vbase = j * kv_dim + kvh * hd;
                let vj = &c.v[vbase..vbase + hd];
                let mut acc = 0.0f32;
                for d in 0..hd {
                    acc += dctx[d] * vj[d];
                    dv[vbase + d] += p[j] * dctx[d];
                }
                *dpj = acc;
            }
            // softmax backward: dscore_j = p_j (dp_j − Σ_l p_l dp_l)
            let dot: f32 = (0..=t).map(|j| p[j] * dp[j]).sum();
            let qbase = t * q_dim + h * hd;
            for j in 0..=t {
                let ds = p[j] * (dp[j] - dot) * scale;
                let kbase = j * kv_dim + kvh * hd;
                for d in 0..hd {
                    dq[qbase + d] += ds * c.k[kbase + d];
                    dk[kbase + d] += ds * c.q[qbase + d];
                }
            }
        }
    }

    // RoPE backward (transpose rotation) on dq, dk.
    for t in 0..seq {
        rope_apply(
            &mut dq[t * q_dim..t * q_dim + q_dim],
            nh,
            hd,
            cfg.rope_dim,
            t,
            cfg.rope_base,
            cfg.rope_type,
            &cfg.rope_scaling,
            true,
        );
        rope_apply(
            &mut dk[t * kv_dim..t * kv_dim + kv_dim],
            nkv,
            hd,
            cfg.rope_dim,
            t,
            cfg.rope_base,
            cfg.rope_type,
            &cfg.rope_scaling,
            true,
        );
    }

    let dxq = lin_backward(&attn.wq, &c.xn, &dq, seq, &mut g.wq);
    let dxk = lin_backward(&attn.wk, &c.xn, &dk, seq, &mut g.wk);
    let dxv = lin_backward(&attn.wv, &c.xn, &dv, seq, &mut g.wv);
    (0..seq * dim).map(|i| dxq[i] + dxk[i] + dxv[i]).collect()
}
