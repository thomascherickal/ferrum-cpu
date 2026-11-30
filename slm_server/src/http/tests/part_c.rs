use super::*;

#[test]
fn validate_gen_boundaries() {
    assert!(validate_gen(&gen_req(5, 0.0, 1.0), 5).is_ok());
    assert!(validate_gen(&gen_req(0, 2.0, 0.001), 5).is_ok());
    let e = validate_gen(&gen_req(6, 0.0, 1.0), 5).unwrap_err();
    assert!(e.1.contains("max_tokens 6") && e.1.contains("limit 5"));
    for t in [-0.1, f32::NAN, f32::INFINITY] {
        let e = validate_gen(&gen_req(1, t, 1.0), 5).unwrap_err();
        assert!(e.1.contains("temperature"), "{}", e.1);
    }
    for p in [0.0, -1.0, 1.01, f32::NAN] {
        let e = validate_gen(&gen_req(1, 0.0, p), 5).unwrap_err();
        assert_eq!(e.0, StatusCode::BAD_REQUEST);
        assert!(e.1.contains("top_p"), "{}", e.1);
    }
}

#[test]
fn validate_gen_repetition_penalty() {
    let mut r = gen_req(1, 0.0, 1.0);
    for p in [0.5, 1.0, 1.3, 100.0] {
        r.repetition_penalty = Some(p);
        assert!(validate_gen(&r, 5).is_ok(), "{p}");
    }
    for p in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        r.repetition_penalty = Some(p);
        let e = validate_gen(&r, 5).unwrap_err();
        assert_eq!(e.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            e.1,
            format!("repetition_penalty must be a positive number, got {p}")
        );
    }
}

#[tokio::test]
async fn generate_fills_the_server_default_penalty() {
    let (tx, rx) = mpsc::channel();
    let mut st = state(tx);
    st.repetition_penalty = 1.7;
    let mut explicit = gen_req(1, 0.0, 1.0);
    explicit.repetition_penalty = Some(2.0);
    let body = GenBody {
        requests: vec![gen_req(1, 0.0, 1.0), explicit],
    };
    let h = tokio::spawn(generate(State(st), Ok(Json(body))));
    let job = tokio::task::spawn_blocking(move || rx.recv().unwrap())
        .await
        .unwrap();
    if let Job::Generate(reqs, reply) = job {
        let got: Vec<_> = reqs.iter().map(|r| r.repetition_penalty).collect();
        assert_eq!(got, [Some(1.7), Some(2.0)]);
        reply.send(Ok(vec![])).unwrap();
    }
    let _ = h.await.unwrap().unwrap();
}

#[test]
fn validate_gen_rejects_empty_stop_and_accepts_omitted_max_tokens() {
    let mut r = gen_req(1, 0.0, 1.0);
    r.stop = vec!["a".into(), String::new()];
    assert_eq!(validate_gen(&r, 5).unwrap_err().1, "empty stop string");
    r.stop.clear();
    r.max_tokens = None;
    assert!(validate_gen(&r, 5).is_ok());
}

#[test]
fn validate_gen_bounds_stop_strings() {
    let mut r = gen_req(1, 0.0, 1.0);
    r.stop = vec!["s".repeat(MAX_STOP_BYTES); MAX_STOPS];
    assert!(validate_gen(&r, 5).is_ok(), "exactly at both limits");
    r.stop.push("x".into());
    let e = validate_gen(&r, 5).unwrap_err();
    assert!(
        e.1.contains("17 stop strings") && e.1.contains("16"),
        "{}",
        e.1
    );
    r.stop = vec!["s".repeat(MAX_STOP_BYTES + 1)];
    let e = validate_gen(&r, 5).unwrap_err();
    assert_eq!(e.0, StatusCode::BAD_REQUEST);
    assert!(e.1.contains("1025 bytes"), "{}", e.1);
}
