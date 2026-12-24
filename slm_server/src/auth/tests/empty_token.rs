use super::*;

#[tokio::test]
async fn empty_token_rejects_all_non_health_requests() {
    let r = with_bearer_token(
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/x", post(|| async { "secret" })),
        "",
    );
    let req = |m: &str, uri: &str, auth: Option<&str>| {
        let mut b = axum::http::Request::builder().method(m).uri(uri);
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::empty()).unwrap()
    };
    assert_eq!(
        r.clone()
            .oneshot(req("GET", "/health", None))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    for auth in [None, Some("Bearer "), Some("Bearer x")] {
        assert_eq!(
            r.clone()
                .oneshot(req("POST", "/v1/x", auth))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED,
            "{auth:?}"
        );
    }
}
