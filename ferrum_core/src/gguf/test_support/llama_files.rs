//! Minimal llama GGUFs built through the shared writer, for loader errors.
use crate::gguf::format::GGML_F32;
use crate::gguf::{Gguf, MetaValue};
use crate::quant::QKind;

/// A llama GGUF from (dims, tensors) via the shared writer. `meta` values
/// are U32 unless listed in `meta64` (U64).
pub(in crate::gguf) fn llama_file(
    meta: &[(&str, u32)],
    meta64: &[(&str, u64)],
    ts: &[(&str, &[u64])],
) -> Gguf {
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    for &(k, v) in meta {
        b.meta(&format!("llama.{k}"), MetaValue::U32(v));
    }
    for &(k, v) in meta64 {
        b.meta(&format!("llama.{k}"), MetaValue::U64(v));
    }
    for &(name, dims) in ts {
        let n = dims.iter().product::<u64>() as usize;
        b.tensor(name, dims, GGML_F32, vec![0u8; 4 * n]);
    }
    Gguf::parse(b.into_bytes()).unwrap()
}

/// Run `load_llama` in both precisions; both must fail fast with `want`.
pub(in crate::gguf) fn llama_err(g: &Gguf, want: &str) {
    let t = std::time::Instant::now();
    for prec in [Some(QKind::Int8), None] {
        let e = g.load_llama_prec(prec).err().expect("must be rejected");
        assert!(e.to_string().contains(want), "{e}");
    }
    assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
}

/// Valid 1-layer llama shapes: dim 2, 1 head (head_dim 2), ffn 2, vocab 3.
pub(in crate::gguf) const L_META: [(&str, u32); 4] = [
    ("embedding_length", 2),
    ("block_count", 1),
    ("attention.head_count", 1),
    ("feed_forward_length", 2),
];

pub(in crate::gguf) fn l_tensors() -> Vec<(&'static str, Vec<u64>)> {
    [
        ("token_embd.weight", vec![2, 3]),
        ("blk.0.attn_norm.weight", vec![2]),
        ("blk.0.attn_q.weight", vec![2, 2]),
        ("blk.0.attn_k.weight", vec![2, 2]),
        ("blk.0.attn_v.weight", vec![2, 2]),
        ("blk.0.attn_output.weight", vec![2, 2]),
        ("blk.0.ffn_norm.weight", vec![2]),
        ("blk.0.ffn_gate.weight", vec![2, 2]),
        ("blk.0.ffn_up.weight", vec![2, 2]),
        ("blk.0.ffn_down.weight", vec![2, 2]),
        ("output_norm.weight", vec![2]),
    ]
    .into()
}

/// `l_tensors()` with `name`'s dims replaced (or `name` dropped if `None`),
/// plus `extra` metadata overriding `L_META`.
pub(in crate::gguf) fn l_file(name: &str, dims: Option<Vec<u64>>, extra: &[(&str, u32)]) -> Gguf {
    let mut meta: Vec<(&str, u32)> = L_META.to_vec();
    meta.retain(|(k, _)| !extra.iter().any(|(e, _)| e == k));
    meta.extend_from_slice(extra);
    let ts: Vec<(&str, Vec<u64>)> = l_tensors()
        .into_iter()
        .filter_map(|(n, d)| match (n == name, &dims) {
            (true, Some(nd)) => Some((n, nd.clone())),
            (true, None) => None,
            _ => Some((n, d)),
        })
        .collect();
    let ts: Vec<(&str, &[u64])> = ts.iter().map(|(n, d)| (*n, &d[..])).collect();
    llama_file(&meta, &[], &ts)
}
