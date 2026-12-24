use super::*;

#[tokio::test]
async fn limit_inflight_sheds_load_and_releases_permits() {
    use tower::ServiceExt;
    let (tx, rx) = mpsc::channel::<Job>();
    let t = std::thread::spawn(move || {
        for job in rx {
            if let Job::Rolling(_, _, r) = job {
                let _ = r.send(Ok(vec![json!(1)]));
            }
        }
    });
    let mut st0 = state(tx.clone());
    st0.inflight = Arc::new(Semaphore::new(0));
    let e = submit(&st0, |r| {
        Job::Rolling(vec![], Arc::new(AtomicBool::new(false)), r)
    })
    .await
    .unwrap_err();
    assert_eq!(e.0, StatusCode::SERVICE_UNAVAILABLE);
    // Malformed JSON fails with 400 before acquiring an inflight permit (slowloris protection).
    let r = Router::new()
        .route("/v1/loglikelihood_rolling", post(loglikelihood_rolling))
        .with_state(st0.clone());
    let bad = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/loglikelihood_rolling")
        .header("content-type", "application/json")
        .body(axum::body::Body::from("{bad"))
        .unwrap();
    assert_eq!(
        r.oneshot(bad).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    let mut st1 = state(tx);
    st1.inflight = Arc::new(Semaphore::new(1));
    // One permit serves any number of sequential requests (it is returned each time).
    for _ in 0..3 {
        let out = submit(&st1, |r| {
            Job::Rolling(vec![], Arc::new(AtomicBool::new(false)), r)
        })
        .await;
        assert!(out.is_ok());
    }
    assert_eq!(st1.inflight.available_permits(), 1);
    assert_eq!(st0.inflight.available_permits(), 0);
    drop(st0);
    drop(st1);
    t.join().unwrap();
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
