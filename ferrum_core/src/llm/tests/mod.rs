use super::*;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn lin(in_f: usize, out_f: usize, seed: u64) -> Linear {
    Linear::new(in_f, out_f, det(in_f * out_f, seed), vec![0.0; out_f]).unwrap()
}

fn scaled(factors: &[f32], linear: f32) -> RopeScaling {
    RopeScaling {
        freq_factors: factors.to_vec(),
        linear_factor: linear,
    }
}

// ── Attention ─────────────────────────────────────────────────────────────
fn attention(dim: usize, n_heads: usize, n_kv: usize, hd: usize, seed: u64) -> Attention {
    let qd = n_heads * hd;
    let kvd = n_kv * hd;
    Attention::new(
        lin(dim, qd, seed),
        lin(dim, kvd, seed + 1),
        lin(dim, kvd, seed + 2),
        lin(qd, dim, seed + 3),
        n_heads,
        n_kv,
        hd,
        hd,
        10000.0,
        RopeType::Norm,
    )
    .unwrap()
}

// ── Block + Model ─────────────────────────────────────────────────────────
fn block(dim: usize, n_heads: usize, n_kv: usize, hd: usize, ffn: usize, seed: u64) -> LlamaBlock {
    LlamaBlock {
        attn_norm: RmsNorm::new(vec![1.0; dim], 1e-6),
        attn: attention(dim, n_heads, n_kv, hd, seed),
        ffn_norm: RmsNorm::new(vec![1.0; dim], 1e-6),
        ffn: FeedForward::new(
            lin(dim, ffn, seed + 10),
            lin(dim, ffn, seed + 11),
            lin(ffn, dim, seed + 12),
        ),
    }
}

fn tiny_model() -> LlamaModel {
    let (vocab, dim, hd, ffn) = (12, 16, 4, 32);
    let cfg = LlamaConfig {
        vocab_size: vocab,
        model_dim: dim,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: hd,
        ffn_dim: ffn,
        rope_dim: hd,
        rope_base: 10000.0,
        rope_type: RopeType::Norm,
        rope_scaling: RopeScaling::default(),
        norm_eps: 1e-6,
        context_len: 32,
    };
    LlamaModel {
        cfg,
        tok_emb: det(vocab * dim, 71),
        blocks: vec![block(dim, 4, 2, hd, ffn, 81), block(dim, 4, 2, hd, ffn, 91)],
        final_norm: RmsNorm::new(vec![1.0; dim], 1e-6),
        lm_head: lin(dim, vocab, 101),
        tied_head: false,
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
