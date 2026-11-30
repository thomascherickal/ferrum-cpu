use super::*;

#[tokio::test]
async fn limit_inflight_sheds_load_and_releases_permits() {
    use tower::ServiceExt;
    let (tx, _rx) = mpsc::channel();
    let mk = |permits: usize| {
        let mut st = state(tx.clone());
        st.inflight = Arc::new(Semaphore::new(permits));
        let r = Router::new()
            .route("/x", post(|| async { "ok" }))
            .route_layer(axum::middleware::from_fn_with_state(
                st.clone(),
                limit_inflight,
            ));
        (r, st)
    };
    let req = || {
        axum::http::Request::builder()
            .method("POST")
            .uri("/x")
            .body(axum::body::Body::empty())
            .unwrap()
    };
    let (r, st) = mk(0);
    let resp = r.oneshot(req()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let (r, st1) = mk(1);
    // One permit serves any number of sequential requests (it is returned each time).
    for _ in 0..3 {
        let resp = r.clone().oneshot(req()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(st1.inflight.available_permits(), 1);
    assert_eq!(st.inflight.available_permits(), 0);
}

#[test]
fn a_job_cancelled_while_queued_is_skipped_when_dequeued() {
    let stats = Arc::new(StubStats::default());
    let st = stats.clone();
    let (jobs, _info, _alive) =
        spawn(move || Ok((Backend::Stub(st), info_for(&model(0), b"")))).unwrap();
    let req = |max, flag: &Arc<AtomicBool>| GenRequest {
        cancel: Some(flag.clone()),
        max_tokens: Some(max),
        ..serde_json::from_value(json!({"prompt": "a"})).unwrap()
    };
    let (fa, fb) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let (ta, ra) = oneshot::channel();
    let (tb, rb) = oneshot::channel();
    jobs.send(Job::Generate(vec![req(400, &fa)], ta)).unwrap();
    wait_for("A running", || stats.ticks.load(Ordering::SeqCst) > 0);
    jobs.send(Job::Generate(vec![req(400, &fb)], tb)).unwrap();
    // B's client leaves while it waits; then A's does too.
    fb.store(true, Ordering::Relaxed);
    fa.store(true, Ordering::Relaxed);
    ra.blocking_recv().unwrap().unwrap();
    rb.blocking_recv().unwrap().unwrap();
    assert_eq!(stats.started.load(Ordering::SeqCst), 1, "B never started");
    assert!(stats.ticks.load(Ordering::SeqCst) < 400);
}
