use super::*;

#[test]
fn metadata_dims_must_match_the_weights_they_describe() {
    // Control: the consistent file loads, tied head and all.
    let m = l_file("", None, &[]).load_llama_prec(None).unwrap();
    assert_eq!(
        (m.cfg.vocab_size, m.cfg.model_dim, m.blocks.len()),
        (3, 2, 1)
    );
    // A head count / key length that does not match attn_q (it would size
    // the q/context buffers at decode time) - including one whose product
    // with head_dim overflows.
    llama_err(
        &l_file("", None, &[("attention.head_count", 1 << 20)]),
        "attn_q",
    );
    llama_err(
        &l_file("", None, &[("attention.key_length", 1 << 20)]),
        "attn_q",
    );
    let ts = l_tensors();
    let ts: Vec<(&str, &[u64])> = ts.iter().map(|(n, d)| (*n, &d[..])).collect();
    let meta: Vec<(&str, u32)> = L_META
        .into_iter()
        .filter(|(k, _)| *k != "attention.head_count")
        .collect();
    let huge = &[
        ("attention.head_count", 1 << 40),
        ("attention.key_length", 1 << 40),
    ];
    llama_err(&llama_file(&meta, huge, &ts), "overflow");
    let huge_kv = &[
        ("attention.head_count_kv", 1 << 40),
        ("attention.key_length", 1 << 40),
    ];
    llama_err(&llama_file(&L_META, huge_kv, &ts), "overflow");
    // Missing block_count; each other projection / norm checked too.
    let no_blocks: Vec<(&str, u32)> = L_META
        .into_iter()
        .filter(|(k, _)| *k != "block_count")
        .collect();
    llama_err(&llama_file(&no_blocks, &[], &ts), "block_count");
    for (name, dims) in [
        ("blk.0.attn_v.weight", Some(vec![2, 3])),
        ("blk.0.attn_output.weight", Some(vec![3, 2])),
        ("blk.0.ffn_up.weight", Some(vec![2, 3])),
        ("blk.0.attn_norm.weight", None),
        ("blk.0.ffn_norm.weight", None),
    ] {
        let short = name.trim_start_matches("blk.0.");
        llama_err(&l_file(name, dims, &[]), short.trim_end_matches(".weight"));
    }
}
