use super::*;

#[test]
fn repetition_penalty_flag() {
    let c = parse_args(&a(&["--model", "m", "--repetition-penalty", "1.3"])).unwrap();
    assert_eq!(c.limits.repetition_penalty, 1.3);
    for bad in ["0", "nan", "inf"] {
        let e = parse_args(&a(&["--model", "m", "--repetition-penalty", bad]));
        assert!(
            e.unwrap_err()
                .starts_with("--repetition-penalty must be a positive number"),
            "{bad}"
        );
    }
    assert_eq!(
        parse_args(&a(&["--model", "m", "--repetition-penalty", "x"])).unwrap_err(),
        "--repetition-penalty: cannot parse 'x'"
    );
    assert_eq!(
        parse_args(&a(&["--model", "m", "--repetition-penalty"])).unwrap_err(),
        "--repetition-penalty needs a value"
    );
}

#[test]
fn zero_limits_are_rejected_naming_the_flag() {
    for f in ["--max-batch", "--max-chars", "--max-body", "--max-tokens"] {
        let e = parse_args(&a(&["--model", "m", f, "0"])).unwrap_err();
        assert_eq!(e, format!("{f} must be at least 1 (got 0)"));
    }
}

#[test]
fn token_and_allow_unauthenticated_flags() {
    let c = parse_args(&a(&["--model", "m", "--token", "t0k"])).unwrap();
    assert_eq!(
        (c.token.as_deref(), c.allow_unauthenticated),
        (Some("t0k"), false)
    );
    // the bare flag takes no value, wherever it appears
    let c = parse_args(&a(&["--allow-unauthenticated", "--model", "m"])).unwrap();
    assert!(c.allow_unauthenticated && c.token.is_none());
    assert_eq!(
        parse_args(&a(&["--model", "m", "--token"])).unwrap_err(),
        "--token needs a value"
    );
    assert_eq!(
        parse_args(&a(&["--model", "m", "--token", ""])).unwrap_err(),
        "--token must not be empty"
    );
}

#[test]
fn loopback_hosts() {
    for h in ["127.0.0.1", "::1", "localhost", "LocalHost"] {
        assert!(is_loopback(h), "{h}");
    }
    for h in [
        "0.0.0.0",
        "::",
        "192.168.1.5",
        "example.com",
        "127.0.0.2",
        "",
    ] {
        assert!(!is_loopback(h), "{h}");
    }
}

#[tokio::test]
async fn non_loopback_without_a_token_is_refused_before_loading_the_model() {
    // The model path does not exist: the guard must fire first.
    let mut c = cfg("/nonexistent/m.gguf".into(), "0.0.0.0", 0);
    let e = run(c.clone(), std::future::ready(())).await.unwrap_err();
    assert!(
        e.contains("refusing to listen on non-loopback host 0.0.0.0")
            && e.contains("FERRUM_TOKEN")
            && e.contains("--allow-unauthenticated"),
        "{e}"
    );
    // With a token, or with the explicit opt-out, it gets past the guard.
    c.token = Some("t".into());
    let e = run(c.clone(), std::future::ready(())).await.unwrap_err();
    assert!(e.starts_with("cannot read"), "{e}");
    c.token = None;
    c.allow_unauthenticated = true;
    let e = run(c, std::future::ready(())).await.unwrap_err();
    assert!(e.starts_with("cannot read"), "{e}");
}

#[test]
fn missing_model_is_usage() {
    assert_eq!(parse_args(&[]).unwrap_err(), USAGE);
    assert_eq!(parse_args(&a(&["--port", "1"])).unwrap_err(), USAGE);
}
