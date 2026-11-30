use super::*;

#[test]
fn limit_flags_reach_the_running_server() {
    let mf = ModelFile::new("limits");
    let (mut child, _err, addr) = spawn(
        &mf.path,
        &[
            "--max-batch",
            "2",
            "--max-chars",
            "40",
            "--max-tokens",
            "10",
            "--max-body",
            "1500",
        ],
    );
    let gen = |reqs: Vec<Value>| post(&addr, "/v1/generate", &json!({ "requests": reqs }));
    let one = |prompt: &str, n: u32| json!({"prompt": prompt, "max_tokens": n});

    // Exactly at each limit is fine, one over is a 400 naming the limit.
    assert_eq!(gen(vec![one("a", 10), one("b", 10)]).0, 200);
    let (s, v) = gen(vec![one("a", 1), one("b", 1), one("c", 1)]);
    assert_eq!(s, 400);
    assert!(v["error"].as_str().unwrap().contains("max_batch"), "{v}");
    assert_eq!(gen(vec![one(&"p".repeat(40), 1)]).0, 200);
    let (s, v) = gen(vec![one(&"p".repeat(41), 1)]);
    assert_eq!(s, 400);
    assert!(v["error"].as_str().unwrap().contains("max_chars"), "{v}");
    let (s, v) = gen(vec![one("a", 11)]);
    assert_eq!(s, 400);
    assert!(v["error"].as_str().unwrap().contains("max_tokens"), "{v}");
    // A body past --max-body is refused before it is parsed.
    let big = json!({"requests": [one(&"p".repeat(2000), 1)]}).to_string();
    assert_eq!(http(&addr, "POST", "/v1/generate", &big).0, 413);
    assert_eq!(http(&addr, "GET", "/health", "").0, 200);

    assert_graceful(sigint_and_wait(&mut child));
}

#[test]
fn zero_or_malformed_numeric_flags_exit_one_before_the_model_is_read() {
    for flag in ["--max-batch", "--max-chars", "--max-body", "--max-tokens"] {
        let o = Command::new(BIN)
            .args(["--model", "/nonexistent/m.gguf", flag, "0"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{flag} 0");
        assert!(
            err.contains(&format!("{flag} must be at least 1 (got 0)")),
            "{err}"
        );
        assert!(!err.contains("cannot read"), "{err}");
        for bad in ["abc", "1.5", "-1", "99999999999999999999999"] {
            let o = Command::new(BIN)
                .args(["--model", "/nonexistent/m.gguf", flag, bad])
                .output()
                .unwrap();
            assert_eq!(o.status.code(), Some(1), "{flag} {bad}");
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(
                err.starts_with("error: ") && !err.contains("cannot read"),
                "{err}"
            );
        }
    }
    let o = Command::new(BIN)
        .args([
            "--model",
            "/nonexistent/m.gguf",
            "--repetition-penalty",
            "0",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1));
    assert!(
        err.contains("--repetition-penalty must be a positive number"),
        "{err}"
    );
    assert!(!err.contains("cannot read"), "{err}");
    let o = Command::new(BIN)
        .args(["--model", "/nonexistent/m.gguf", "--port", "70000"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
}
