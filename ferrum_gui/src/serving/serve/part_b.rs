use super::*;

/// Check the form and turn it into the server's own `Config`.
pub(super) fn validate(p: ServeParams) -> Result<Config, String> {
    checked_path("model path", &p.model_path, true)?;
    let host = p.host.trim().to_string();
    if host.is_empty() {
        return Err("host is required (127.0.0.1 keeps the server on this machine)".into());
    }
    for (name, v) in [
        ("max batch", p.max_batch),
        ("max chars", p.max_chars),
        ("max body", p.max_body),
        ("max tokens", p.max_tokens),
    ] {
        if v == 0 {
            return Err(format!("{name} must be at least 1 (got 0)"));
        }
    }
    let quant = match p.quant.as_deref().map(str::trim).filter(|q| !q.is_empty()) {
        // Same parser as the CLI and `commands::parse_quant`; `serving` may not depend on `commands`.
        Some(q) => ferrum_core::memory::import_precision(&q.to_lowercase())
            .ok_or_else(|| format!("quant must be int4 | int8 | f32 (got '{q}')"))?,
        None => Config::default().quant,
    };
    if !(p.repetition_penalty.is_finite() && p.repetition_penalty > 0.0) {
        return Err(format!(
            "repetition penalty must be a positive number (got {})",
            p.repetition_penalty
        ));
    }
    let token = p.token.filter(|t| !t.is_empty());
    if let Some(t) = &token {
        if t.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err("token must be one word without spaces or control characters".into());
        }
    }
    if token.is_none() && !is_loopback(&host) {
        return Err(format!(
            "host {host} is not this machine, so a bearer token is required: type one or press Generate"
        ));
    }
    Ok(Config {
        model: p.model_path,
        host,
        port: p.port,
        limits: Limits {
            max_batch: p.max_batch,
            max_chars: p.max_chars,
            max_body: p.max_body,
            max_tokens: p.max_tokens,
            repetition_penalty: p.repetition_penalty,
        },
        token,
        allow_unauthenticated: false,
        quant,
        force: p.force,
    })
}

/// The address to type on this machine: a wildcard bind is reached through loopback.
pub(super) fn display_url(addr: SocketAddr) -> String {
    let ip = match addr.ip() {
        ip if ip.is_unspecified() && ip.is_ipv4() => "127.0.0.1".parse().expect("literal"),
        ip if ip.is_unspecified() => "::1".parse().expect("literal"),
        ip => ip,
    };
    format!("http://{}", SocketAddr::new(ip, addr.port()))
}

/// The last `serve-log` line of a server that ended.
pub(super) fn stopped_line<E: std::fmt::Display>(result: Result<(), E>) -> String {
    match result {
        Ok(()) => "ferrum-serve: stopped".to_string(),
        Err(e) => format!("ferrum-serve: stopped with an error: {e}"),
    }
}

/// Wait up to `wait` for the server task to end; cut it off when a request keeps it busy.
pub(super) fn wait_for_end(task: &JoinHandle<()>, wait: Duration) -> Result<(), String> {
    let deadline = Instant::now() + wait;
    while !task.inner().is_finished() {
        if Instant::now() > deadline {
            task.abort();
            return Err(format!(
                "the server did not stop within {} s (a request was still running); it was cut off",
                wait.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}
