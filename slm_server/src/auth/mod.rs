//! Bearer-token gate: every route except `GET /health` needs `Authorization: Bearer <token>`.

use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// Wrap `router` so that every request but `GET /health` must carry `token`. The gate is the
/// outermost layer, so a rejected request is never read, queued or counted in flight.
/// An empty `token` rejects every non-health request.
pub fn with_bearer_token(router: Router, token: &str) -> Router {
    let want: Arc<Option<Vec<u8>>> = if token.is_empty() {
        Arc::new(None)
    } else {
        Arc::new(Some(Sha256::digest(token.as_bytes()).to_vec()))
    };
    router.layer(from_fn_with_state(want, gate))
}

/// Compare SHA-256 digests with no early exit: the time does not depend on how much of the
/// token matched (nor on its length).
fn matches(given: &str, want: &[u8]) -> bool {
    let d = Sha256::digest(given.as_bytes());
    d.len() == want.len() && d.iter().zip(want).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

async fn gate(State(want): State<Arc<Option<Vec<u8>>>>, req: Request, next: Next) -> Response {
    let health = req.method() == Method::GET && req.uri().path() == "/health";
    let authed = want.as_deref().is_some_and(|want| {
        req.headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split_once(' '))
            .is_some_and(|(scheme, t)| scheme.eq_ignore_ascii_case("bearer") && matches(t, want))
    });
    if health || authed {
        return next.run(req).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({"error": "missing or invalid bearer token"})),
    )
        .into_response()
}

#[cfg(test)]
mod tests;
