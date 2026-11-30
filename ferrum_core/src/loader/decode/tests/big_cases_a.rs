use super::*;

/// Broken-file cases for the big embedding bundle (part 1): (what, expected error text, edit).
pub(super) fn big_cases_a() -> Cases {
    vec![
        (
            "missing block tensor",
            "missing tensor 'l1.ffn2.weight'",
            Box::new(|_, ts| ts.retain(|t| t.0 != "l1.ffn2.weight")),
        ),
        (
            "missing embedding",
            "missing tensor 'l0.pos'",
            Box::new(|_, ts| ts.retain(|t| t.0 != "l0.pos")),
        ),
        (
            "missing layernorm",
            "missing tensor 'l2.gamma'",
            Box::new(|_, ts| ts.retain(|t| t.0 != "l2.gamma")),
        ),
        (
            "huge block context",
            "block context × dim",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.1.context".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "block context × dim overflows",
            "overflows",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.1.context".into(), MetaValue::U64(u64::MAX));
            }),
        ),
        (
            "huge embedding seq",
            "l0.pos",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.0.seq".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "block heads do not divide the width",
            "divisible by num_heads",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.1.heads".into(), MetaValue::U32(3));
            }),
        ),
    ]
}
