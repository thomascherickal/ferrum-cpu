use super::*;

#[tokio::test]
async fn run_serves_until_shutdown() {
    let path = model_file("ok");
    // Ephemeral port; shutdown fires once the server has had a moment to start.
    let r = run(cfg(path.clone(), "127.0.0.1", 0), async {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await
    })
    .await;
    std::fs::remove_file(path).ok();
    assert_eq!(r, Ok(()));
}

#[tokio::test]
async fn run_missing_model_file() {
    let e = run(
        cfg("/nonexistent/m.gguf".into(), "127.0.0.1", 0),
        std::future::ready(()),
    )
    .await
    .unwrap_err();
    assert!(e.starts_with("cannot read /nonexistent/m.gguf"), "{e}");
}

#[tokio::test]
async fn run_corrupt_model_file() {
    let p = std::env::temp_dir().join(format!("ferrum-serve-{}-bad", std::process::id()));
    std::fs::write(&p, b"garbage").unwrap();
    let e = run(
        cfg(p.to_string_lossy().into(), "127.0.0.1", 0),
        std::future::ready(()),
    )
    .await
    .unwrap_err();
    std::fs::remove_file(p).ok();
    assert!(!e.is_empty());
}

#[tokio::test]
async fn run_bind_failure() {
    let path = model_file("bind");
    let mut c = cfg(path.clone(), "256.256.256.256", 0);
    c.allow_unauthenticated = true;
    let e = run(c, std::future::ready(())).await.unwrap_err();
    std::fs::remove_file(path).ok();
    assert!(e.starts_with("cannot bind 256.256.256.256:0"), "{e}");
}

#[test]
fn token_accepts_leading_dash_except_help() {
    for tok in ["-secret", "--abc-123", "-"] {
        let c = parse_args(&a(&["--model", "m", "--token", tok])).unwrap();
        assert_eq!(c.token.as_deref(), Some(tok));
    }
    for help in ["-h", "--help"] {
        let e = parse_args(&a(&["--model", "m", "--token", help])).unwrap_err();
        assert_eq!(e, "--token needs a value");
    }
}
