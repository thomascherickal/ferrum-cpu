use super::*;

#[derive(Clone)]
pub(super) struct AppState {
    pub(super) jobs: mpsc::Sender<Job>,
    pub(super) info: Arc<Info>,
    /// Dead once the model thread has exited (it holds the only strong ref).
    pub(super) alive: Weak<()>,
    pub(super) max_batch: usize,
    pub(super) max_chars: usize,
    pub(super) max_tokens: usize,
    pub(super) repetition_penalty: f32,
    pub(super) inflight: Arc<Semaphore>,
}

/// Load the Ferrum model in `bytes` (a model file) and build the router, spawning the
/// model thread. Also returns the model's [`Info`].
pub fn app(bytes: Vec<u8>, limits: Limits) -> Result<(Router, Info), String> {
    Ok(router(spawn_model_thread(bytes)?, limits))
}

/// Load the model file at `path` and build the router. Ferrum's own models (`gpt2` /
/// `ferrum` layouts) load exactly as [`app`] does and ignore `quant`; an imported
/// `llama`/`qwen2` GGUF loads at in-memory precision `quant` (`None` = f32) after a RAM
/// guard that refuses an estimate over 90 % of the available memory unless `force`; any
/// other architecture is refused.
pub fn app_from_file(
    path: &str,
    quant: Option<QKind>,
    force: bool,
    limits: Limits,
) -> Result<(Router, Info), String> {
    let file = load::open(path, quant, force, available_memory_bytes())?;
    Ok(router(spawn(move || load::load(file))?, limits))
}

pub(super) fn router((jobs, info, alive): Spawned, limits: Limits) -> (Router, Info) {
    let state = AppState {
        jobs,
        info: Arc::new(info.clone()),
        alive,
        max_batch: limits.max_batch,
        max_chars: limits.max_chars,
        max_tokens: limits.max_tokens,
        repetition_penalty: limits.repetition_penalty,
        inflight: Arc::new(Semaphore::new(MAX_INFLIGHT)),
    };
    let router = Router::new()
        .route("/health", get(health))
        .route(
            "/v1/info",
            get(|State(s): State<AppState>| async move { Json((*s.info).clone()) }),
        )
        .route("/v1/loglikelihood", post(loglikelihood))
        .route("/v1/loglikelihood_rolling", post(loglikelihood_rolling))
        .route("/v1/generate", post(generate))
        .layer(DefaultBodyLimit::max(limits.max_body))
        .fallback(|| async { ApiError(StatusCode::NOT_FOUND, "not found".into()) })
        .method_not_allowed_fallback(|| async {
            ApiError(StatusCode::METHOD_NOT_ALLOWED, "method not allowed".into())
        })
        .with_state(state);
    (router, info)
}

/// Liveness: 503 once the model thread is gone.
pub(super) async fn health(State(s): State<AppState>) -> Result<Json<&'static str>, ApiError> {
    if s.alive.strong_count() == 0 {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "model thread stopped".into(),
        ));
    }
    Ok(Json("ok"))
}
