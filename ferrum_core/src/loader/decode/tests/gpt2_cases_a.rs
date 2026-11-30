use super::*;

/// Broken-file cases for gpt2 files (part 1): (what, expected error text, edit).
pub(super) fn gpt2_cases_a() -> Cases {
    vec![
        (
            "missing epsilon",
            "layer_norm_epsilon",
            Box::new(|kv, _| {
                kv.remove("gpt2.attention.layer_norm_epsilon");
            }),
        ),
        (
            "epsilon not a number",
            "layer_norm_epsilon",
            Box::new(move |kv, _| {
                kv.insert("gpt2.attention.layer_norm_epsilon".into(), s("x"));
            }),
        ),
        (
            "epsilon is not Ferrum's",
            "uses 0.00001",
            Box::new(|kv, _| {
                kv.insert(
                    "gpt2.attention.layer_norm_epsilon".into(),
                    MetaValue::F32(1e-6),
                );
            }),
        ),
        (
            "missing dim",
            "gpt2.embedding_length",
            Box::new(|kv, _| {
                kv.remove("gpt2.embedding_length");
            }),
        ),
        (
            "dim not an int",
            "gpt2.block_count",
            Box::new(move |kv, _| {
                kv.insert("gpt2.block_count".into(), s("2"));
            }),
        ),
        (
            "no tokens",
            "tokenizer.ggml.tokens",
            Box::new(|kv, _| {
                kv.remove("tokenizer.ggml.tokens");
            }),
        ),
        (
            "tokens not strings",
            "tokenizer.ggml.tokens",
            Box::new(move |kv, _| set_tokens(kv, &|t| *t = vec![MetaValue::U32(3)])),
        ),
        (
            "no token types",
            "tokenizer.ggml.token_type",
            Box::new(|kv, _| {
                kv.remove("tokenizer.ggml.token_type");
            }),
        ),
        (
            "token types not i32",
            "tokenizer.ggml.token_type",
            Box::new(move |kv, _| {
                kv.insert(
                    "tokenizer.ggml.token_type".into(),
                    MetaValue::Array(vec![s("1")]),
                );
            }),
        ),
        (
            "type count",
            "token types",
            Box::new(|kv, _| {
                if let Some(MetaValue::Nums(NumArray::I32(t))) =
                    kv.get_mut("tokenizer.ggml.token_type")
                {
                    t.pop();
                }
            }),
        ),
        (
            "merge result missing",
            "no unique token",
            Box::new(move |kv, _| {
                if let Some(MetaValue::Array(mg)) = kv.get_mut("tokenizer.ggml.merges") {
                    mg[0] = s("q z");
                }
            }),
        ),
    ]
}
