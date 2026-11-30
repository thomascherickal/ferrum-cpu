use super::*;

#[tokio::test]
async fn health_is_open_everything_else_needs_the_token() {
    assert_eq!(call("GET", "/health", None).await.0, StatusCode::OK);
    // Only GET /health is exempt.
    assert_eq!(
        call("POST", "/health", None).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        call("POST", "/v1/x", None).await.0,
        StatusCode::UNAUTHORIZED
    );
    // Unknown routes do not leak a 404 to an unauthenticated caller.
    assert_eq!(call("GET", "/nope", None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(
        call("POST", "/v1/x", Some("Bearer s3cret")).await.0,
        StatusCode::OK
    );
    // POST /health is gated, but a caller with the token reaches its handler.
    assert_eq!(
        call("POST", "/health", Some("Bearer s3cret")).await.0,
        StatusCode::OK
    );
    assert_eq!(
        call("POST", "/v1/x", Some("bearer s3cret")).await.0,
        StatusCode::OK,
        "the scheme is case-insensitive"
    );
}

#[tokio::test]
async fn wrong_or_malformed_credentials_are_401_with_challenge() {
    for auth in [
        "Bearer wrong",
        "Bearer s3cre",
        "Bearer s3cret2",
        "Bearer ",
        "Bearer",
        "s3cret",
        "Basic czNjcmV0",
    ] {
        let (s, www) = call("POST", "/v1/x", Some(auth)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{auth}");
        assert_eq!(www.as_deref(), Some("Bearer"), "{auth}");
    }
}

#[tokio::test]
async fn the_401_body_is_the_documented_json_error() {
    let resp = router()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/x")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        json!({"error": "missing or invalid bearer token"})
    );
}

#[test]
fn matches_compares_the_whole_token() {
    let want = Sha256::digest(b"abc").to_vec();
    assert!(matches("abc", &want));
    assert!(!matches("abd", &want));
    assert!(!matches("", &want));
    assert!(!matches("abc", &want[..31]));
}
