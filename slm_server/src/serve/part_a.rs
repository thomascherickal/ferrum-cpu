use super::*;

/// Receives one line per finished request (`POST /v1/generate -> 200`).
pub type RequestLog = Arc<dyn Fn(String) + Send + Sync>;

/// A loaded model on a bound socket, not yet serving.
pub struct Bound {
    /// The address actually bound (the real port when `--port 0` was asked for).
    pub addr: SocketAddr,
    pub info: Info,
    /// The startup lines `ferrum-serve` prints: model and address, then the auth state.
    pub banner: Vec<String>,
    /// Requests answered so far, rejected ones (401, 404, 503) included.
    pub requests: Arc<AtomicU64>,
    pub(super) listener: tokio::net::TcpListener,
    pub(super) router: Router,
}

#[derive(Clone)]
pub(super) struct Tally {
    pub(super) requests: Arc<AtomicU64>,
    pub(super) log: Option<RequestLog>,
}

/// Count every request and, when asked, log it. The outermost layer, so it sees what the token
/// gate rejects too.
pub(super) async fn tally(State(t): State<Tally>, req: Request, next: Next) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let resp = next.run(req).await;
    t.requests.fetch_add(1, Ordering::Relaxed);
    if let Some(log) = &t.log {
        // The path is the client's; keep a hostile one from flooding a log view.
        let path: String = path.chars().take(120).collect();
        log(format!("{method} {path} -> {}", resp.status().as_u16()));
    }
    resp
}

/// Check that `cfg` may listen where it asks, load the model and bind. Blocking work (reading
/// and parsing the model) happens here, before the socket opens.
pub async fn bind(cfg: Config, request_log: Option<RequestLog>) -> Result<Bound, String> {
    if cfg.token.is_none() && !cfg.allow_unauthenticated && !is_loopback(&cfg.host) {
        return Err(format!(
            "refusing to listen on non-loopback host {} without a bearer token: set FERRUM_TOKEN \
(or --token), or pass --allow-unauthenticated",
            cfg.host
        ));
    }
    let (router, info) = app_from_file(&cfg.model, cfg.quant, cfg.force, cfg.limits.clone())?;
    let router = match &cfg.token {
        Some(t) => with_bearer_token(router, t),
        None => router,
    };
    let requests = Arc::new(AtomicU64::new(0));
    let router = router.layer(from_fn_with_state(
        Tally {
            requests: requests.clone(),
            log: request_log,
        },
        tally,
    ));
    let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port))
        .await
        .map_err(|e| format!("cannot bind {}:{}: {e}", cfg.host, cfg.port))?;
    let addr = crate::str_err(listener.local_addr())?;
    let auth = match (&cfg.token, is_loopback(&cfg.host)) {
        (Some(_), _) => "ON (bearer token required, except GET /health)",
        (None, true) => "OFF (loopback only)",
        (None, false) => "OFF (--allow-unauthenticated: anyone who can reach this port can use it)",
    };
    let banner = vec![
        format!(
            "ferrum-serve: {} ({} params, context {}, vocab {}) on http://{addr}",
            cfg.model, info.params, info.context_len, info.vocab
        ),
        format!("ferrum-serve: auth {auth}"),
    ];
    Ok(Bound {
        addr,
        info,
        banner,
        requests,
        listener,
        router,
    })
}

impl Bound {
    /// Serve until `shutdown` resolves; in-flight requests finish first.
    pub async fn serve(
        self,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> Result<(), String> {
        crate::str_err(
            axum::serve(self.listener, self.router)
                .with_graceful_shutdown(shutdown)
                .await,
        )
    }
}
