use super::*;

#[test]
fn the_form_is_checked_like_the_cli_and_becomes_the_servers_config() {
    let dir = tmp("serve_validate");
    let model = dir.join("m.gguf");
    std::fs::write(&model, b"x").unwrap();
    let m = model.to_string_lossy().into_owned();

    let c = validate(form(&m)).unwrap();
    assert_eq!(
        (c.host.as_str(), c.port, c.token.clone()),
        ("127.0.0.1", 0, None)
    );
    assert_eq!(c.limits, Limits::default());
    assert!(!c.allow_unauthenticated);

    // A blank token is no token; a token is kept as typed.
    let mut p = form(&m);
    p.token = Some(String::new());
    assert_eq!(validate(p).unwrap().token, None);
    let mut p = form(&m);
    p.token = Some("abc123".into());
    assert_eq!(validate(p).unwrap().token.as_deref(), Some("abc123"));

    // Zero limits, as `--max-batch 0` etc.
    for field in ["max batch", "max chars", "max body", "max tokens"] {
        let mut p = form(&m);
        match field {
            "max batch" => p.max_batch = 0,
            "max chars" => p.max_chars = 0,
            "max body" => p.max_body = 0,
            _ => p.max_tokens = 0,
        }
        assert_eq!(
            validate(p).unwrap_err(),
            format!("{field} must be at least 1 (got 0)")
        );
    }
    let mut p = form(&m);
    p.host = "  ".into();
    assert!(validate(p).unwrap_err().contains("host is required"));

    // Off this machine only with a token.
    for host in ["0.0.0.0", "::", "192.168.1.5", "example.com"] {
        let mut p = form(&m);
        p.host = host.into();
        let e = validate(p).unwrap_err();
        assert!(e.contains("bearer token is required"), "{host}: {e}");
        let mut p = form(&m);
        p.host = host.into();
        p.token = Some("t".into());
        assert!(validate(p).is_ok(), "{host}");
    }
    for host in ["127.0.0.1", "::1", "localhost", " LocalHost "] {
        let mut p = form(&m);
        p.host = host.into();
        assert!(validate(p).is_ok(), "{host}");
    }
    // A token a client could not send.
    for t in ["a b", "a\nb", "tab\t"] {
        let mut p = form(&m);
        p.token = Some(t.into());
        assert!(validate(p).unwrap_err().contains("token must be"), "{t:?}");
    }
    // The model path goes through the path checks.
    let mut p = form("/nope/m.gguf");
    p.host = "127.0.0.1".into();
    assert!(validate(p).unwrap_err().contains("does not exist"));
    assert!(validate(form("/dev/null"))
        .unwrap_err()
        .contains("not allowed"));
    let _ = std::fs::remove_dir_all(dir);
}
