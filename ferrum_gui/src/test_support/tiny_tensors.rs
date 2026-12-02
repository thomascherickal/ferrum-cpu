//! The tiny llama GGUF's F32 tensors: deterministic values, in the file's tensor order.

use super::Tiny;
use ferrum_core::GgufBuilder;

const GGML_F32: u32 = 0;

fn gen(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((seed * 131 + i * 17) % 101) as f32 / 500.0) - 0.1)
        .collect()
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}

/// One F32 tensor of the given dims filled from `seed`.
fn t(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: usize) {
    let n: usize = dims.iter().product::<u64>() as usize;
    b.tensor(name, dims, GGML_F32, f32_bytes(&gen(seed, n)));
}

impl Tiny {
    pub(super) fn write_tensors(&self, b: &mut GgufBuilder) {
        let Tiny {
            dim,
            n_layers,
            n_heads,
            ffn,
            vocab,
            ..
        } = *self;
        let head_dim = dim / n_heads;
        t(b, "token_embd.weight", &[dim as u64, vocab as u64], 1);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            t(b, &format!("{p}.attn_norm.weight"), &[dim as u64], 10 + i);
            let qkv = (n_heads * head_dim) as u64;
            t(b, &format!("{p}.attn_q.weight"), &[dim as u64, qkv], 20 + i);
            t(b, &format!("{p}.attn_k.weight"), &[dim as u64, qkv], 30 + i);
            t(b, &format!("{p}.attn_v.weight"), &[dim as u64, qkv], 40 + i);
            t(
                b,
                &format!("{p}.attn_output.weight"),
                &[qkv, dim as u64],
                50 + i,
            );
            t(b, &format!("{p}.ffn_norm.weight"), &[dim as u64], 60 + i);
            t(
                b,
                &format!("{p}.ffn_gate.weight"),
                &[dim as u64, ffn as u64],
                70 + i,
            );
            t(
                b,
                &format!("{p}.ffn_up.weight"),
                &[dim as u64, ffn as u64],
                80 + i,
            );
            t(
                b,
                &format!("{p}.ffn_down.weight"),
                &[ffn as u64, dim as u64],
                90 + i,
            );
        }
        t(b, "output_norm.weight", &[dim as u64], 200);
        t(b, "output.weight", &[dim as u64, vocab as u64], 201);
    }
}
