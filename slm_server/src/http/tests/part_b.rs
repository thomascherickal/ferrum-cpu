use super::*;

#[tokio::test]
async fn submit_maps_ok_and_model_error() {
    let (tx, rx) = mpsc::channel::<Job>();
    let t = std::thread::spawn(move || {
        for job in rx {
            let (texts, reply) = match job {
                Job::Rolling(t, r) => (t, r),
                Job::Score(_, r) | Job::Generate(_, r) | Job::Panic(r) | Job::Pool(_, r) => {
                    (vec!["other".into()], r)
                }
            };
            let _ = reply.send(if texts.is_empty() {
                Ok(vec![json!(1)])
            } else {
                Err("bad".into())
            });
        }
    });
    let s = state(tx);
    let Json(v) = submit(&s, |r| Job::Rolling(vec![], r)).await.unwrap();
    assert_eq!(v, json!({"results": [1]}));
    let e = submit(&s, |r| Job::Rolling(vec!["x".into()], r))
        .await
        .unwrap_err();
    assert_eq!(
        (e.0, e.1.as_str()),
        (StatusCode::UNPROCESSABLE_ENTITY, "bad")
    );
    let e = submit(&s, |r| Job::Score(vec![], r)).await.unwrap_err();
    assert_eq!(
        (e.0, e.1.as_str()),
        (StatusCode::UNPROCESSABLE_ENTITY, "bad")
    );
    let e = submit(&s, |r| Job::Generate(vec![], r)).await.unwrap_err();
    assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    let e = submit(&s, Job::Panic).await.unwrap_err();
    assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    let e = submit(&s, |r| Job::Pool(false, r)).await.unwrap_err();
    assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    drop(s);
    t.join().unwrap();
}

#[tokio::test]
async fn model_thread_survives_a_panicking_job() {
    let m = model(0);
    let (tx, _info, alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    let mut s = state(tx);
    s.alive = alive;
    let e = submit(&s, Job::Panic).await.unwrap_err();
    assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(e.1.contains("model panicked: boom"), "{}", e.1);
    // next request still served, and health still ok
    let Json(v) = submit(&s, |r| Job::Rolling(vec!["abc".into()], r))
        .await
        .unwrap();
    assert_eq!(v["results"].as_array().unwrap().len(), 1);
    assert!(health(State(s)).await.is_ok());
}

/// Regression: a panic on a `parallel.rs` pool worker (not the model thread)
/// failed that request with a clean 422, but killed the worker, so every later
/// parallel matmul failed too. The server must answer an error, not hang, and
/// keep serving afterwards.
#[tokio::test]
async fn pool_worker_panic_is_an_error_and_the_server_keeps_serving() {
    let m = model(0);
    let (tx, _info, alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    let mut s = state(tx);
    s.alive = alive;
    for _ in 0..(2 * ferrum_core::parallel::num_threads() + 2) {
        let e = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            submit(&s, |r| Job::Pool(true, r)),
        )
        .await
        .expect("must not hang")
        .unwrap_err();
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(e.1.contains("panicked"), "{}", e.1);
        let Json(v) = submit(&s, |r| Job::Pool(false, r)).await.unwrap();
        assert_eq!(v["results"][0].as_f64(), Some(2048.0));
    }
    assert!(health(State(s)).await.is_ok());
}

#[tokio::test]
async fn health_is_503_when_model_thread_gone() {
    let (tx, _rx) = mpsc::channel();
    let e = health(State(state(tx))).await.unwrap_err();
    assert_eq!(
        (e.0, e.1.as_str()),
        (StatusCode::SERVICE_UNAVAILABLE, "model thread stopped")
    );
}
