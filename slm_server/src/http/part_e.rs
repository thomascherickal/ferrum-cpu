use super::*;

pub(super) async fn loglikelihood_rolling(
    State(s): State<AppState>,
    body: Result<Json<RollingBody>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(b) = body.map_err(reject)?;
    check(&s, b.texts.len(), b.texts.iter().map(|t| t.chars().count()))?;
    submit(&s, |tx| Job::Rolling(b.texts, tx)).await
}
