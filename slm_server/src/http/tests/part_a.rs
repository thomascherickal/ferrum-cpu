use super::*;

#[test]
fn check_accepts_limits_and_rejects_over() {
    let (tx, _rx) = mpsc::channel();
    let s = state(tx);
    assert!(check(&s, 0, std::iter::empty()).is_ok());
    assert!(check(&s, 2, [3, 1].into_iter()).is_ok());
    let e = check(&s, 3, std::iter::empty()).unwrap_err();
    assert_eq!(e.0, StatusCode::BAD_REQUEST);
    assert!(e.1.contains("max_batch 2"));
    let e = check(&s, 1, [4].into_iter()).unwrap_err();
    assert_eq!(e.0, StatusCode::BAD_REQUEST);
    assert!(e.1.contains("4 chars") && e.1.contains("max_chars 3"));
}

#[tokio::test]
async fn api_error_renders_json_body() {
    use http_body_util::BodyExt;
    let resp = ApiError(StatusCode::IM_A_TEAPOT, "boom".into()).into_response();
    assert_eq!(resp.status(), StatusCode::IM_A_TEAPOT);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({"error": "boom"})
    );
}

#[tokio::test]
async fn reject_maps_413_and_everything_else_to_400() {
    use axum::extract::FromRequest;
    use axum::http::Request;
    // A body over the limit: the length-limited body errors while being read.
    let too_big = Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::new(http_body_util::Limited::new(
            axum::body::Body::from("x".repeat(100)),
            10,
        )))
        .unwrap();
    let rej = Json::<Value>::from_request(too_big, &()).await.unwrap_err();
    let e = reject(rej);
    assert_eq!(e.0, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(!e.1.is_empty());
    let bad = Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from("{nope"))
        .unwrap();
    let rej = Json::<Value>::from_request(bad, &()).await.unwrap_err();
    assert_eq!(reject(rej).0, StatusCode::BAD_REQUEST);
    let no_ct = Request::builder()
        .body(axum::body::Body::from("{}"))
        .unwrap();
    let rej = Json::<Value>::from_request(no_ct, &()).await.unwrap_err();
    assert_eq!(reject(rej).0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn submit_reports_stopped_model_thread() {
    // Receiver gone: send fails.
    let (tx, rx) = mpsc::channel();
    drop(rx);
    let e = submit(&state(tx), |r| {
        Job::Rolling(vec![], Arc::new(AtomicBool::new(false)), r)
    })
    .await
    .unwrap_err();
    assert_eq!(
        (e.0, e.1.as_str()),
        (StatusCode::SERVICE_UNAVAILABLE, "model thread stopped")
    );
    // Thread takes the job but drops the reply without answering.
    let (tx, rx) = mpsc::channel();
    let t = std::thread::spawn(move || drop(rx.recv().unwrap()));
    let e = submit(&state(tx), |r| {
        Job::Rolling(vec![], Arc::new(AtomicBool::new(false)), r)
    })
    .await
    .unwrap_err();
    t.join().unwrap();
    assert_eq!(
        (e.0, e.1.as_str()),
        (StatusCode::SERVICE_UNAVAILABLE, "model thread stopped")
    );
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
