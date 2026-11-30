use super::*;
#[test]
fn serve_start_status_requests_logs_and_stop_through_ipc_over_a_real_socket() {
    let (app, w) = app();
    let dir = tmp("serve_e2e");
    let model = tiny_model_file(&dir);
    let logs = collect(&app, "serve-log");

    // Nothing is running yet; stopping nothing is not an error.
    assert_eq!(
        call(&w, "serve_status", json!({})).unwrap()["running"],
        false
    );
    assert_eq!(call(&w, "serve_stop", json!({})).unwrap()["running"], false);

    let st = call(&w, "serve_start", start_body(&model, None)).unwrap();
    assert_eq!(st["running"], true);
    let url = st["url"].as_str().unwrap().to_string();
    assert!(
        url.starts_with("http://127.0.0.1:") && !url.ends_with(":0"),
        "{url}"
    );

    // A second start is refused while this one runs, and so is a stop-less restart.
    let e = call(&w, "serve_start", start_body(&model, None)).unwrap_err();
    assert_eq!(e["code"], "busy", "{e}");
    assert_eq!(msg(&e), "a model server is already running");

    // The real routes over a real socket.
    assert_eq!(
        http(&url, "GET", "/health", None, None),
        (200, "\"ok\"".into())
    );
    let (code, body) = http(
        &url,
        "POST",
        "/v1/generate",
        None,
        Some(r#"{"requests":[{"prompt":"ab","max_tokens":4}]}"#),
    );
    assert_eq!(code, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["results"][0]["text"].is_string(), "{v}");
    let (code, body) = http(&url, "GET", "/v1/info", None, None);
    assert_eq!(code, 200);
    assert!(body.contains("model_sha256"), "{body}");
    assert_eq!(http(&url, "GET", "/nope", None, None).0, 404);

    // The counter counts all four, and the log holds the banner and one line per request.
    let status = call(&w, "serve_status", json!({})).unwrap();
    assert_eq!(
        (status["running"].clone(), status["requests"].clone()),
        (json!(true), json!(4))
    );
    assert_eq!(status["url"], url.as_str());
    wait_for(&logs, 6); // two banner lines, four requests
    let lines: Vec<String> = logs
        .lock()
        .unwrap()
        .iter()
        .map(|l| serde_json::from_str::<String>(l).unwrap())
        .collect();
    assert!(
        lines[0].starts_with("ferrum-serve: ") && lines[0].contains(&url[7..]),
        "{lines:?}"
    );
    assert!(lines[1].contains("auth OFF (loopback only)"), "{lines:?}");
    assert_eq!(
        &lines[2..],
        [
            "GET /health -> 200",
            "POST /v1/generate -> 200",
            "GET /v1/info -> 200",
            "GET /nope -> 404"
        ]
    );

    // Stop is graceful and complete: the port is closed and the slot is free again.
    let stopped = call(&w, "serve_stop", json!({})).unwrap();
    assert_eq!(
        (stopped["running"].clone(), stopped["requests"].clone()),
        (json!(false), json!(4))
    );
    assert!(std::net::TcpStream::connect(url.strip_prefix("http://").unwrap()).is_err());
    assert_eq!(
        call(&w, "serve_status", json!({})).unwrap()["running"],
        false
    );
    wait_for(&logs, 7);
    assert_eq!(
        logs.lock().unwrap().last().unwrap(),
        "\"ferrum-serve: stopped\""
    );

    // And it starts again once stopped.
    let again = call(&w, "serve_start", start_body(&model, None)).unwrap();
    assert_eq!(again["running"], true);
    call(&w, "serve_stop", json!({})).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}
