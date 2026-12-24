use super::*;
use axum::body::Body;
use axum::routing::{get, post};
use http_body_util::BodyExt;
use tower::ServiceExt;

fn router() -> Router {
    with_bearer_token(
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/health", post(|| async { "posted" }))
            .route("/v1/x", post(|| async { "secret" })),
        "s3cret",
    )
}

async fn call(method: &str, uri: &str, auth: Option<&str>) -> (StatusCode, Option<String>) {
    let mut b = axum::http::Request::builder().method(method).uri(uri);
    if let Some(a) = auth {
        b = b.header("authorization", a);
    }
    let resp = router()
        .oneshot(b.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let www = resp
        .headers()
        .get("www-authenticate")
        .map(|v| v.to_str().unwrap().to_string());
    (resp.status(), www)
}

mod empty_token;
mod part_a;
