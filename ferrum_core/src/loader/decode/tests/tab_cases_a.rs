use super::*;

/// Broken-file cases for the tabular bundle (part 1): (what, expected error text, edit).
pub(super) fn tab_cases_a() -> Cases {
    vec![
        (
            "format",
            "ferrum.format",
            Box::new(|kv, _| {
                kv.insert("ferrum.format".into(), MetaValue::U32(2));
            }),
        ),
        (
            "no metadata",
            "ferrum.metadata",
            Box::new(|kv, _| {
                kv.remove("ferrum.metadata");
            }),
        ),
        (
            "no layer count",
            "ferrum.layer_count",
            Box::new(|kv, _| {
                kv.remove("ferrum.layer_count");
            }),
        ),
        (
            "type not a string",
            "ferrum.layer.0.type",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.0.type".into(), MetaValue::U32(0));
            }),
        ),
        (
            "unknown type",
            "unknown layer type 'conv'",
            Box::new(move |kv, _| {
                kv.insert("ferrum.layer.0.type".into(), s("conv"));
            }),
        ),
        (
            "bad activation",
            "bad activation kind 99",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.1.kind".into(), MetaValue::U32(99));
            }),
        ),
        (
            "activation > u8",
            "bad activation kind 300",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.1.kind".into(), MetaValue::U32(300));
            }),
        ),
        (
            "missing bias",
            "missing tensor 'l2.bias'",
            Box::new(|_, ts| ts.retain(|t| t.0 != "l2.bias")),
        ),
        (
            "huge linear width",
            "l0.weight",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer.0.out".into(), MetaValue::U64(1 << 40));
            }),
        ),
        (
            "huge layer count",
            "ferrum.layer.4.type",
            Box::new(|kv, _| {
                kv.insert("ferrum.layer_count".into(), MetaValue::U64(1 << 40));
            }),
        ),
    ]
}
