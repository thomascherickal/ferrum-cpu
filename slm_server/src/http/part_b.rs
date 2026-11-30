use super::*;

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

/// Map axum's JSON rejection: oversized body -> 413, anything else -> 400.
pub(super) fn reject(e: JsonRejection) -> ApiError {
    let status = if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        StatusCode::PAYLOAD_TOO_LARGE
    } else {
        StatusCode::BAD_REQUEST
    };
    ApiError(status, e.body_text())
}

/// Reject a batch of `n` texts with the given char lengths if it exceeds the limits.
pub(super) fn check(
    s: &AppState,
    n: usize,
    lens: impl Iterator<Item = usize>,
) -> Result<(), ApiError> {
    if n > s.max_batch {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("batch of {n} exceeds max_batch {}", s.max_batch),
        ));
    }
    if let Some(len) = lens.into_iter().find(|&l| l > s.max_chars) {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("text of {len} chars exceeds max_chars {}", s.max_chars),
        ));
    }
    Ok(())
}

/// Queue a job on the model thread and await its reply.
pub(super) async fn submit(
    s: &AppState,
    make: impl FnOnce(Reply) -> Job,
) -> Result<Json<Value>, ApiError> {
    let stopped = || {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "model thread stopped".into(),
        )
    };
    let (tx, rx) = oneshot::channel();
    s.jobs.send(make(tx)).map_err(|_| stopped())?;
    match rx.await {
        Ok(Ok(results)) => Ok(Json(json!({"results": results}))),
        Ok(Err(e)) => Err(ApiError(StatusCode::UNPROCESSABLE_ENTITY, e)),
        Err(_) => Err(stopped()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LlRequest {
    pub(super) context: String,
    pub(super) continuation: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LlBody {
    pub(super) requests: Vec<LlRequest>,
}

pub(super) async fn loglikelihood(
    State(s): State<AppState>,
    body: Result<Json<LlBody>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(b) = body.map_err(reject)?;
    let lens = b
        .requests
        .iter()
        .map(|r| r.context.chars().count() + r.continuation.chars().count());
    check(&s, b.requests.len(), lens)?;
    let reqs = b
        .requests
        .into_iter()
        .map(|r| (r.context, r.continuation))
        .collect();
    submit(&s, |tx| Job::Score(reqs, tx)).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RollingBody {
    pub(super) texts: Vec<String>,
}
