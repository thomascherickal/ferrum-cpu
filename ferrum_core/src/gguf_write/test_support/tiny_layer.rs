//! One layer's tensors of the tiny `llama` fixture (+ optional q/k/v biases).
use super::tiny_llama::f32t;
use crate::gguf_write::builder::GgufBuilder;

/// Layer `i`: norms, q/k/v/output projections (GGUF dims `[n_in, n_out]`) and FFN.
pub(super) fn add_tiny_layer(
    b: &mut GgufBuilder,
    i: usize,
    dim: usize,
    head_dim: usize,
    n_heads: usize,
    ffn: usize,
    with_qkv_bias: bool,
) {
    let p = format!("blk.{i}");
    f32t(b, &format!("{p}.attn_norm.weight"), &[dim as u64], 10 + i);
    // Projections: GGUF dims [n_in, n_out].
    f32t(
        b,
        &format!("{p}.attn_q.weight"),
        &[dim as u64, (n_heads * head_dim) as u64],
        20 + i,
    );
    if with_qkv_bias {
        f32t(
            b,
            &format!("{p}.attn_q.bias"),
            &[(n_heads * head_dim) as u64],
            300 + i,
        );
    }
    f32t(
        b,
        &format!("{p}.attn_k.weight"),
        &[dim as u64, (n_heads * head_dim) as u64],
        30 + i,
    );
    if with_qkv_bias {
        f32t(
            b,
            &format!("{p}.attn_k.bias"),
            &[(n_heads * head_dim) as u64],
            310 + i,
        );
    }
    f32t(
        b,
        &format!("{p}.attn_v.weight"),
        &[dim as u64, (n_heads * head_dim) as u64],
        40 + i,
    );
    if with_qkv_bias {
        f32t(
            b,
            &format!("{p}.attn_v.bias"),
            &[(n_heads * head_dim) as u64],
            320 + i,
        );
    }
    f32t(
        b,
        &format!("{p}.attn_output.weight"),
        &[(n_heads * head_dim) as u64, dim as u64],
        50 + i,
    );
    f32t(b, &format!("{p}.ffn_norm.weight"), &[dim as u64], 60 + i);
    f32t(
        b,
        &format!("{p}.ffn_gate.weight"),
        &[dim as u64, ffn as u64],
        70 + i,
    );
    f32t(
        b,
        &format!("{p}.ffn_up.weight"),
        &[dim as u64, ffn as u64],
        80 + i,
    );
    f32t(
        b,
        &format!("{p}.ffn_down.weight"),
        &[ffn as u64, dim as u64],
        90 + i,
    );
}
