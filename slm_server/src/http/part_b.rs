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

/// Queue a job on the model thread and await its reply. Acquires an in-flight permit here
/// (after JSON extraction and validation) so slow or malformed bodies cannot exhaust permits.
pub(super) async fn submit(
    s: &AppState,
    make: impl FnOnce(Reply) -> Job,
) -> Result<Json<Value>, ApiError> {
    let _permit = s.inflight.clone().try_acquire_owned().map_err(|_| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("too many requests in flight (max {MAX_INFLIGHT})"),
        )
    })?;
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
        Ok(Err(JobError::Model(e))) => Err(ApiError(StatusCode::UNPROCESSABLE_ENTITY, e)),
        Ok(Err(JobError::Panic)) => Err(ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal server error".into(),
        )),
        Err(_) => Err(stopped()),
    }
}
