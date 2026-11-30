use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GenBody {
    pub(super) requests: Vec<GenRequest>,
}

/// Boundary checks for one generate request.
pub(super) fn validate_gen(r: &GenRequest, max_tokens: usize) -> Result<(), ApiError> {
    let bad = |m: String| Err(ApiError(StatusCode::BAD_REQUEST, m));
    if let Some(n) = r.max_tokens.filter(|&n| n > max_tokens) {
        return bad(format!(
            "max_tokens {n} exceeds max_tokens limit {max_tokens}"
        ));
    }
    if !(r.temperature.is_finite() && r.temperature >= 0.0) {
        return bad(format!(
            "temperature must be finite and >= 0, got {}",
            r.temperature
        ));
    }
    if !(r.top_p > 0.0 && r.top_p <= 1.0) {
        return bad(format!("top_p must be in (0, 1], got {}", r.top_p));
    }
    if let Some(p) = r
        .repetition_penalty
        .filter(|p| !(p.is_finite() && *p > 0.0))
    {
        return bad(format!(
            "repetition_penalty must be a positive number, got {p}"
        ));
    }
    if r.stop.len() > MAX_STOPS {
        return bad(format!(
            "{} stop strings exceed the limit of {MAX_STOPS}",
            r.stop.len()
        ));
    }
    if r.stop.iter().any(|s| s.is_empty()) {
        return bad("empty stop string".into());
    }
    if let Some(s) = r.stop.iter().find(|s| s.len() > MAX_STOP_BYTES) {
        return bad(format!(
            "a stop string of {} bytes exceeds the limit of {MAX_STOP_BYTES}",
            s.len()
        ));
    }
    Ok(())
}

pub(super) async fn generate(
    State(s): State<AppState>,
    body: Result<Json<GenBody>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(mut b) = body.map_err(reject)?;
    check(
        &s,
        b.requests.len(),
        b.requests.iter().map(|r| r.prompt.chars().count()),
    )?;
    b.requests
        .iter()
        .try_for_each(|r| validate_gen(r, s.max_tokens))?;
    // An omitted max_tokens is min(64, the server limit), so a small --max-tokens still works.
    for r in &mut b.requests {
        r.max_tokens
            .get_or_insert(DEFAULT_MAX_TOKENS.min(s.max_tokens));
        r.repetition_penalty.get_or_insert(s.repetition_penalty);
    }
    // Dropped with the handler future when the client disconnects: sets the flag every
    // request of the batch carries, so the model thread skips or ends them.
    let (guard, flag) = CancelOnDrop::new();
    for r in &mut b.requests {
        r.cancel = Some(flag.clone());
    }
    let out = submit(&s, |tx| Job::Generate(b.requests, tx)).await;
    guard.disarm();
    out
}
