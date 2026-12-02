//! A tiny but complete llama/qwen2-arch GGUF with random f32 weights.
use super::llama_meta::{assemble, llama_meta};
use super::tbuf::TBuf;

/// A tiny but complete llama/qwen2-arch GGUF (2 layers, MHA), f32 weights.
/// `with_output` controls whether an explicit LM head is written (else the
/// loader ties it to the embedding); `with_bias` adds Qwen2-style q/k/v
/// attention biases. `n_meta` must equal the metadata KV count written.
pub(in crate::gguf) fn synth_llama_cfg(arch: &str, with_output: bool, with_bias: bool) -> Vec<u8> {
    let (vocab, dim, n_heads, n_layers, ffn) = (10usize, 8usize, 2usize, 2usize, 16usize);
    let head_dim = dim / n_heads;
    let qd = n_heads * head_dim; // = dim here
    let mut seed = 12345u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };

    let mut t = TBuf::new();
    t.add(
        "token_embd.weight",
        &[dim as u64, vocab as u64],
        &rnd(vocab * dim),
    );
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        t.add(
            &format!("{p}.attn_norm.weight"),
            &[dim as u64],
            &vec![1.0; dim],
        );
        t.add(
            &format!("{p}.attn_q.weight"),
            &[dim as u64, qd as u64],
            &rnd(dim * qd),
        );
        t.add(
            &format!("{p}.attn_k.weight"),
            &[dim as u64, qd as u64],
            &rnd(dim * qd),
        );
        t.add(
            &format!("{p}.attn_v.weight"),
            &[dim as u64, qd as u64],
            &rnd(dim * qd),
        );
        if with_bias {
            t.add(&format!("{p}.attn_q.bias"), &[qd as u64], &rnd(qd));
            t.add(&format!("{p}.attn_k.bias"), &[qd as u64], &rnd(qd));
            t.add(&format!("{p}.attn_v.bias"), &[qd as u64], &rnd(qd));
        }
        t.add(
            &format!("{p}.attn_output.weight"),
            &[qd as u64, dim as u64],
            &rnd(qd * dim),
        );
        t.add(
            &format!("{p}.ffn_norm.weight"),
            &[dim as u64],
            &vec![1.0; dim],
        );
        t.add(
            &format!("{p}.ffn_gate.weight"),
            &[dim as u64, ffn as u64],
            &rnd(dim * ffn),
        );
        t.add(
            &format!("{p}.ffn_up.weight"),
            &[dim as u64, ffn as u64],
            &rnd(dim * ffn),
        );
        t.add(
            &format!("{p}.ffn_down.weight"),
            &[ffn as u64, dim as u64],
            &rnd(ffn * dim),
        );
    }
    t.add("output_norm.weight", &[dim as u64], &vec![1.0; dim]);
    if with_output {
        t.add(
            "output.weight",
            &[dim as u64, vocab as u64],
            &rnd(dim * vocab),
        );
    }

    let (meta, n_meta) = llama_meta(arch, dim, n_heads, n_layers, ffn);
    assemble(&t, &meta, n_meta)
}

pub(in crate::gguf) fn synth_llama() -> Vec<u8> {
    synth_llama_cfg("llama", true, false)
}
