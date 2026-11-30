use super::*;

#[test]
fn a_token_server_refuses_requests_without_it_and_never_shows_it() {
    let (app, w) = app();
    let dir = tmp("serve_token");
    let model = tiny_model_file(&dir);
    let logs = collect(&app, "serve-log");
    // A token: 401 without it, 200 with it, /health stays open.
    let st = call(&w, "serve_start", start_body(&model, Some("s3cret-token"))).unwrap();
    let url = st["url"].as_str().unwrap().to_string();
    assert_eq!(http(&url, "GET", "/health", None, None).0, 200);
    assert_eq!(http(&url, "GET", "/v1/info", None, None).0, 401);
    assert_eq!(
        http(&url, "GET", "/v1/info", Some("Bearer wrong"), None).0,
        401
    );
    assert_eq!(
        http(&url, "GET", "/v1/info", Some("Bearer s3cret-token"), None).0,
        200
    );
    // The token is nowhere in what the page can see.
    wait_for(&logs, 2 + 4); // two banner lines, four requests
    let all = logs.lock().unwrap().join("\n");
    assert!(
        all.contains("auth ON") && !all.contains("s3cret-token"),
        "{all}"
    );
    assert!(!call(&w, "serve_status", json!({}))
        .unwrap()
        .to_string()
        .contains("s3cret"));
    call(&w, "serve_stop", json!({})).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn start_errors_reach_the_ui_as_structured_errors_and_leave_the_slot_free() {
    let (_app, w) = app();
    let dir = tmp("serve_errors");
    let model = tiny_model_file(&dir);

    let mut body = start_body(&model, None);
    body["params"]["host"] = json!("0.0.0.0");
    let e = call(&w, "serve_start", body).unwrap_err();
    assert_eq!(e["code"], "invalid", "{e}");
    assert!(msg(&e).contains("bearer token is required"), "{e}");

    let mut body = start_body(&model, None);
    body["params"]["maxBatch"] = json!(0);
    assert!(
        msg(&call(&w, "serve_start", body).unwrap_err()).contains("max batch must be at least 1")
    );

    let e = call(&w, "serve_start", start_body("/nope/m.gguf", None)).unwrap_err();
    assert_eq!(e["code"], "not_found", "{e}");

    // A file that is not a model fails while loading, and the slot is free afterwards.
    let junk = dir.join("junk.gguf");
    std::fs::write(&junk, b"not a model").unwrap();
    let e = call(&w, "serve_start", start_body(&junk.to_string_lossy(), None)).unwrap_err();
    assert!(!msg(&e).is_empty(), "{e}");
    // A port that cannot be bound (taken by this very listener) is an error naming it.
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut body = start_body(&model, None);
    body["params"]["port"] = json!(taken.local_addr().unwrap().port());
    let e = call(&w, "serve_start", body).unwrap_err();
    assert!(msg(&e).contains("cannot bind"), "{e}");
    // Nothing is left running, so a good start works.
    assert_eq!(
        call(&w, "serve_status", json!({})).unwrap()["running"],
        false
    );
    let st = call(&w, "serve_start", start_body(&model, None)).unwrap();
    assert_eq!(st["running"], true);
    call(&w, "serve_stop", json!({})).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_last_log_line_says_how_the_server_ended() {
    assert_eq!(stopped_line(Ok::<(), String>(())), "ferrum-serve: stopped");
    assert_eq!(
        stopped_line(Err("address in use")),
        "ferrum-serve: stopped with an error: address in use"
    );
}

#[test]
fn a_server_kept_busy_by_a_request_is_cut_off_after_the_wait() {
    // A task that never ends stands in for a request that does not finish.
    let stuck = tauri::async_runtime::spawn(std::future::pending::<()>());
    let e = wait_for_end(&stuck, Duration::from_secs(1)).unwrap_err();
    assert_eq!(
        e,
        "the server did not stop within 1 s (a request was still running); it was cut off"
    );
    let done = tauri::async_runtime::spawn(async {});
    assert!(wait_for_end(&done, Duration::from_secs(5)).is_ok());
}
