use super::*;

#[test]
fn metadata_dims_must_match_the_embedding_ffn_norm_and_head_shapes() {
    // An embedding of the right shape that cannot be decoded.
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    for (k, v) in L_META {
        b.meta(&format!("llama.{k}"), MetaValue::U32(v));
    }
    b.tensor("token_embd.weight", &[2, 3], 99, vec![0; 24]);
    llama_err(
        &Gguf::parse(b.into_bytes()).unwrap(),
        "unsupported for sizing",
    );
    // A KV head count that does not match attn_k.
    llama_err(
        &l_file("", None, &[("attention.head_count_kv", 2)]),
        "attn_k",
    );
    // feed_forward_length not matching the FFN weights.
    llama_err(
        &l_file("", None, &[("feed_forward_length", 1 << 20)]),
        "ffn_gate",
    );
    llama_err(
        &l_file("blk.0.ffn_down.weight", Some(vec![2, 3]), &[]),
        "ffn_down",
    );
    // embedding_length not matching token_embd, or a 2-D [1, 6] reshaping.
    llama_err(
        &l_file("", None, &[("embedding_length", 1 << 20)]),
        "vocab × dim",
    );
    llama_err(
        &l_file("token_embd.weight", Some(vec![1, 6]), &[]),
        "vocab × dim",
    );
    // Norm weights must be `dim` long.
    llama_err(
        &l_file("blk.0.attn_norm.weight", Some(vec![3]), &[]),
        "attn_norm",
    );
    llama_err(
        &l_file("output_norm.weight", Some(vec![1]), &[]),
        "output_norm",
    );
    // An explicit LM head must be [dim, vocab].
    let mut ts = l_tensors();
    ts.push(("output.weight", vec![2, 4]));
    let ts: Vec<(&str, &[u64])> = ts.iter().map(|(n, d)| (*n, &d[..])).collect();
    llama_err(&llama_file(&L_META, &[], &ts), "output.weight");
}

#[test]
fn one_d_embedding_needs_matching_nonzero_vocab_and_dim() {
    let ts = |n: u64| {
        let mut v = l_tensors();
        v[0].1 = vec![n];
        v
    };
    let file = |n: u64, vocab: u32, dim: u32| {
        let t = ts(n);
        let t: Vec<(&str, &[u64])> = t.iter().map(|(n, d)| (*n, &d[..])).collect();
        let mut meta = L_META.to_vec();
        meta[0].1 = dim;
        meta.push(("vocab_size", vocab));
        llama_file(&meta, &[], &t)
    };
    // [6] = 3 × 2 loads; vocab_size from the metadata.
    assert_eq!(
        file(6, 3, 2).load_llama_prec(None).unwrap().cfg.vocab_size,
        3
    );
    // Wrong product, and the empty [0] with dim 0 claiming 2^30 tokens
    // (0 × anything == 0, so only the non-zero check catches it).
    llama_err(&file(6, 4, 2), "vocab × dim");
    llama_err(&file(0, 1 << 30, 0), "vocab × dim");
    // vocab × dim not matching (overflowing usize on 32-bit targets).
    llama_err(&file(6, u32::MAX, u32::MAX), "vocab × dim");
}

#[test]
fn attention_bias_of_the_wrong_length_is_rejected() {
    let mut ts = l_tensors();
    ts.push(("blk.0.attn_q.bias", vec![3])); // dim is 2
    let ts: Vec<(&str, &[u64])> = ts.iter().map(|(n, d)| (*n, &d[..])).collect();
    let g = llama_file(&L_META, &[], &ts);
    llama_err(&g, "wrong length");
}
