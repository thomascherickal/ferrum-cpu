use super::*;

#[tokio::test]
async fn bind_reports_the_real_port_and_the_banner_serve_counts_and_logs_requests() {
    let path = model_file("count");
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = lines.clone();
    let log: RequestLog = Arc::new(move |l| sink.lock().unwrap().push(l));
    let bound = bind(cfg(path.clone(), Some("tok")), Some(log))
        .await
        .unwrap();
    assert_ne!(bound.addr.port(), 0, "port 0 must resolve to a real port");
    assert_eq!(bound.banner.len(), 2);
    assert!(
        bound.banner[0].starts_with("ferrum-serve: ")
            && bound.banner[0].contains(&bound.addr.to_string())
    );
    assert!(bound.banner[1].contains("auth ON"));
    let (addr, requests) = (bound.addr, bound.requests.clone());
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(bound.serve(async {
        let _ = rx.await;
    }));
    let codes = tokio::task::spawn_blocking(move || {
        vec![
            status(addr, "GET", "/health", None),
            status(addr, "GET", "/v1/info", None), // no token
            status(addr, "GET", "/v1/info", Some("Bearer tok")),
            status(addr, "GET", "/nope", Some("Bearer tok")),
        ]
    })
    .await
    .unwrap();
    assert_eq!(codes, [200, 401, 200, 404]);
    assert_eq!(requests.load(Ordering::Relaxed), 4);
    assert_eq!(
        *lines.lock().unwrap(),
        [
            "GET /health -> 200",
            "GET /v1/info -> 401",
            "GET /v1/info -> 200",
            "GET /nope -> 404"
        ]
    );
    tx.send(()).unwrap();
    assert_eq!(server.await.unwrap(), Ok(()));
    std::fs::remove_file(path).ok();
}

#[tokio::test]
async fn bind_without_a_log_still_counts_and_refuses_an_exposed_host_without_a_token() {
    let path = model_file("nolog");
    let b = bind(cfg(path.clone(), None), None).await.unwrap();
    assert!(b.banner[1].contains("auth OFF (loopback only)"));
    let mut open = cfg(path.clone(), None);
    open.host = "0.0.0.0".into();
    let e = bind(open.clone(), None).await.err().unwrap();
    assert!(
        e.contains("refusing to listen on non-loopback host 0.0.0.0"),
        "{e}"
    );
    // Explicitly allowed, it listens and the banner says that nothing guards the port.
    open.allow_unauthenticated = true;
    let b = bind(open, None).await.unwrap();
    assert!(
        b.banner[1].contains("auth OFF (--allow-unauthenticated"),
        "{:?}",
        b.banner
    );
    std::fs::remove_file(path).ok();
}
