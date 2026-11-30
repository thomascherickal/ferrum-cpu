use super::*;

/// SwiGLU FFN forward. When `dropout > 0`, the hidden `silu(g)⊙u` is
/// inverted-dropout masked using a generator seeded by `seed`, so a worker can
/// reproduce the mask in backward from the cache.
pub(in super::super) fn ffn_forward(
    cfg: &LlamaConfig,
    ffn: &FeedForward,
    xn: &[f32],
    seq: usize,
    dropout: f32,
    seed: u64,
) -> FfnCache {
    let f = cfg.ffn_dim;
    let g = lin_forward(&ffn.gate, xn, seq);
    let u = lin_forward(&ffn.up, xn, seq);
    let mut h: Vec<f32> = (0..seq * f).map(|i| silu(g[i]) * u[i]).collect();
    let mask = if dropout > 0.0 {
        let scale = 1.0 / (1.0 - dropout);
        let mut drng = Rng::new(seed);
        let mask: Vec<f32> = (0..h.len())
            .map(|_| {
                if drng.next_f32() < dropout {
                    0.0
                } else {
                    scale
                }
            })
            .collect();
        for (hi, &mi) in h.iter_mut().zip(&mask) {
            *hi *= mi;
        }
        Some(mask)
    } else {
        None
    };
    FfnCache {
        xn: xn.to_vec(),
        g,
        u,
        h,
        mask,
    }
}

pub(in super::super) fn ffn_output(ffn: &FeedForward, c: &FfnCache, seq: usize) -> Vec<f32> {
    lin_forward(&ffn.down, &c.h, seq)
}

pub(super) fn ffn_backward(
    cfg: &LlamaConfig,
    ffn: &FeedForward,
    c: &FfnCache,
    d_f: &[f32],
    seq: usize,
    g: &mut BlockBuf,
) -> Vec<f32> {
    let (dim, f) = (cfg.model_dim, cfg.ffn_dim);
    let d_h_in = lin_backward(&ffn.down, &c.h, d_f, seq, &mut g.down);
    let mut dg = vec![0.0f32; seq * f];
    let mut du = vec![0.0f32; seq * f];
    for i in 0..seq * f {
        // Propagate back through the (optional) inverted-dropout mask to the
        // pre-dropout hidden, then through the SwiGLU gate.
        let d_pre = match &c.mask {
            Some(mask) => d_h_in[i] * mask[i],
            None => d_h_in[i],
        };
        du[i] = d_pre * silu(c.g[i]);
        dg[i] = d_pre * c.u[i] * silu_grad(c.g[i]);
    }
    let dxg = lin_backward(&ffn.gate, &c.xn, &dg, seq, &mut g.gate);
    let dxu = lin_backward(&ffn.up, &c.xn, &du, seq, &mut g.up);
    (0..seq * dim).map(|i| dxg[i] + dxu[i]).collect()
}
