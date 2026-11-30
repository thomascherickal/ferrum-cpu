use super::*;

#[test]
fn defaults_with_only_model() {
    let c = parse_args(&a(&["--model", "m.gguf"])).unwrap();
    assert_eq!(
        c,
        Config {
            model: "m.gguf".into(),
            host: "127.0.0.1".into(),
            port: 8080,
            limits: Limits::default(),
            token: None,
            allow_unauthenticated: false,
            quant: Some(QKind::Int8),
            force: false,
        }
    );
    assert_eq!(
        c,
        Config {
            model: "m.gguf".into(),
            ..Config::default()
        }
    );
}

#[test]
fn quant_and_force_flags() {
    for (v, want) in [
        ("int4", Some(QKind::Int4)),
        ("q8", Some(QKind::Int8)),
        ("f32", None),
        ("none", None),
    ] {
        assert_eq!(
            parse_args(&a(&["--model", "m", "--quant", v]))
                .unwrap()
                .quant,
            want
        );
    }
    assert_eq!(
        parse_args(&a(&["--model", "m", "--quant", "fp8"])).unwrap_err(),
        "--quant must be int4|int8|f32 (got 'fp8')"
    );
    assert_eq!(
        parse_args(&a(&["--model", "m", "--quant"])).unwrap_err(),
        "--quant needs a value"
    );
    // --force takes no value, wherever it appears.
    let c = parse_args(&a(&["--force", "--model", "m"])).unwrap();
    assert!(c.force);
    assert!(!parse_args(&a(&["--model", "m"])).unwrap().force);
}

#[test]
fn all_flags() {
    let c = parse_args(&a(&[
        "--model",
        "m",
        "--host",
        "0.0.0.0",
        "--port",
        "9",
        "--max-batch",
        "2",
        "--max-chars",
        "3",
        "--max-body",
        "4",
        "--max-tokens",
        "5",
    ]))
    .unwrap();
    assert_eq!((c.host.as_str(), c.port), ("0.0.0.0", 9));
    assert_eq!(
        c.limits,
        Limits {
            max_batch: 2,
            max_chars: 3,
            max_body: 4,
            max_tokens: 5,
            repetition_penalty: 1.0
        }
    );
}
