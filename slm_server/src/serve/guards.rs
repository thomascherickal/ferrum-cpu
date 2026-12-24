use super::*;

#[derive(Clone)]
pub(super) struct Tally {
    pub(super) requests: Arc<AtomicU64>,
    pub(super) log: Option<RequestLog>,
}

/// Bound length and strip control characters so a hostile path cannot forge or flood log lines.
pub(super) fn sanitize_log_path(path: &str) -> String {
    path.chars().filter(|c| !c.is_control()).take(120).collect()
}

/// Refuse an unauthenticated bind on a non-loopback host or resolved address.
pub(super) fn check_loopback_guard(cfg: &Config, loopback: bool, what: &str) -> Result<(), String> {
    if cfg.token.is_none() && !cfg.allow_unauthenticated && !loopback {
        return Err(format!(
            "refusing to listen on non-loopback {what} without a bearer token: set \
FERRUM_TOKEN (or --token), or pass --allow-unauthenticated"
        ));
    }
    Ok(())
}

/// Count every request and, when asked, log it. The outermost layer, so it sees what the token
/// gate rejects too.
pub(super) async fn tally(State(t): State<Tally>, req: Request, next: Next) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let resp = next.run(req).await;
    t.requests.fetch_add(1, Ordering::Relaxed);
    if let Some(log) = &t.log {
        let path = sanitize_log_path(&path);
        log(format!("{method} {path} -> {}", resp.status().as_u16()));
    }
    resp
}
