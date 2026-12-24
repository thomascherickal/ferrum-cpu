use super::*;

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
    let (guard, flag) = CancelOnDrop::new();
    let out = submit(&s, |tx| Job::Score(reqs, flag, tx)).await;
    guard.disarm();
    out
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RollingBody {
    pub(super) texts: Vec<String>,
}

pub(super) async fn loglikelihood_rolling(
    State(s): State<AppState>,
    body: Result<Json<RollingBody>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(b) = body.map_err(reject)?;
    check(&s, b.texts.len(), b.texts.iter().map(|t| t.chars().count()))?;
    let (guard, flag) = CancelOnDrop::new();
    let out = submit(&s, |tx| Job::Rolling(b.texts, flag, tx)).await;
    guard.disarm();
    out
}
