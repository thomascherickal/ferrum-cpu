use super::*;

/// Broken-file cases for gpt2 files (part 2): (what, expected error text, edit).
pub(super) fn gpt2_cases_b() -> Cases {
    vec![
        (
            "merge result reused",
            "no unique token",
            Box::new(|kv, _| {
                if let Some(MetaValue::Array(mg)) = kv.get_mut("tokenizer.ggml.merges") {
                    mg[1] = mg[0].clone();
                }
            }),
        ),
        (
            "special not control",
            "not control",
            Box::new(|kv, _| {
                if let Some(MetaValue::Nums(NumArray::I32(t))) =
                    kv.get_mut("tokenizer.ggml.token_type")
                {
                    *t.last_mut().unwrap() = 1;
                }
            }),
        ),
        (
            "missing tensor",
            "missing tensor 'blk.1.ffn_up.bias'",
            Box::new(|_, ts| ts.retain(|t| t.0 != "blk.1.ffn_up.bias")),
        ),
        (
            "wrong dims",
            "position_embd.weight",
            Box::new(|_, ts| {
                for t in ts.iter_mut().filter(|t| t.0 == "position_embd.weight") {
                    t.1 = vec![t.1[1], t.1[0]];
                }
            }),
        ),
        (
            "bad metadata",
            "missing task",
            Box::new(move |kv, _| {
                kv.insert("ferrum.metadata".into(), s("not json"));
            }),
        ),
        (
            "bad normalizer",
            "bad token",
            Box::new(move |kv, _| {
                kv.insert("ferrum.normalizer".into(), s("x"));
            }),
        ),
        (
            "heads do not divide the width",
            "divisible by num_heads",
            Box::new(|kv, _| {
                kv.insert("gpt2.attention.head_count".into(), MetaValue::U32(3));
            }),
        ),
        // Round 3: every metadata dim is tied to a (file-bounded) tensor
        // before it sizes anything, so huge values fail on a shape check.
        (
            "huge context",
            "position_embd.weight",
            Box::new(|kv, _| {
                kv.insert("gpt2.context_length".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "zero width",
            "token_embd.weight",
            Box::new(|kv, _| {
                kv.insert("gpt2.embedding_length".into(), MetaValue::U32(0));
            }),
        ),
        (
            "huge width",
            "token_embd.weight",
            Box::new(|kv, _| {
                kv.insert("gpt2.embedding_length".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "huge ffn",
            "ffn_up.weight",
            Box::new(|kv, _| {
                kv.insert("gpt2.feed_forward_length".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "huge block count",
            "missing tensor 'blk.2.attn_qkv.weight'",
            Box::new(|kv, _| {
                kv.insert("gpt2.block_count".into(), MetaValue::U64(1 << 40));
            }),
        ),
    ]
}
