use super::*;

/// Load the model, start the server and answer with its URL. Fails at once when one is running.
#[tauri::command]
pub async fn serve_start<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: ServeParams,
) -> Result<ServeStatus, CmdError> {
    let cfg = validate(params)?;
    let auth = cfg.token.is_some();
    let guard = state.jobs.start(Job::Serve)?;
    let log = {
        let app = app.clone();
        move |line: String| {
            let _ = app.emit("serve-log", line);
        }
    };
    let request_log = log.clone();
    let bound = blocking(move || {
        // Loading reads and parses the whole model, so it stays off the async threads.
        tauri::async_runtime::block_on(bind(cfg, Some(Arc::new(request_log))))
    })
    .await?;
    for line in &bound.banner {
        log(line.clone());
    }
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let url = display_url(bound.addr);
    let requests = bound.requests.clone();
    let mut slot = state.serve.slot();
    let task = tauri::async_runtime::spawn(async move {
        let _guard = guard; // frees the job slot when the server ends, however it ends
        let result = bound
            .serve(async {
                let _ = stopped.await;
            })
            .await;
        log(stopped_line(result));
    });
    let running = Running {
        url,
        auth,
        requests,
        stop,
        task,
    };
    let status = running.status();
    *slot = Some(running);
    Ok(status)
}

/// Stop the server (in-flight requests finish first) and wait until the model is released.
/// Answers `running: false` also when none was running.
#[tauri::command]
pub async fn serve_stop(state: State<'_, AppState>) -> Result<ServeStatus, CmdError> {
    let running = state.serve.slot().take();
    let Some(r) = running else {
        return Ok(ServeStatus::default());
    };
    let requests = r.requests.load(Ordering::Relaxed);
    let Running { stop, task, .. } = r;
    let _ = stop.send(());
    blocking(move || wait_for_end(&task, STOP_WAIT)).await?;
    Ok(ServeStatus {
        running: false,
        url: None,
        requests,
        auth: false,
    })
}

/// Is a server running, where, and how many requests has it answered.
#[tauri::command]
pub fn serve_status(state: State<'_, AppState>) -> Result<ServeStatus, CmdError> {
    let mut slot = state.serve.slot();
    if slot.as_ref().is_some_and(|r| !r.alive()) {
        *slot = None;
    }
    Ok(slot.as_ref().map(Running::status).unwrap_or_default())
}
