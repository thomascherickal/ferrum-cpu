use super::*;

#[test]
fn a_server_that_ended_by_itself_is_forgotten_by_the_next_status() {
    let (app, w) = app();
    let state = app.state::<crate::AppState>();
    let (stop, _stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tauri::async_runtime::spawn(async {});
    while !task.inner().is_finished() {
        std::thread::sleep(Duration::from_millis(5));
    }
    *state.serve.slot() = Some(Running {
        url: "http://127.0.0.1:1".into(),
        auth: false,
        requests: Arc::new(AtomicU64::new(3)),
        stop,
        task,
    });
    let s = call(&w, "serve_status", json!({})).unwrap();
    assert_eq!(
        s,
        json!({"running": false, "url": null, "requests": 0, "auth": false})
    );
    assert!(state.serve.slot().is_none());

    // And a server task that refuses to finish when `serve_stop` is called returns an IPC error.
    let (stop2, _stopped2) = tokio::sync::oneshot::channel::<()>();
    let stuck = tauri::async_runtime::spawn(std::future::pending::<()>());
    *state.serve.slot() = Some(Running {
        url: "http://127.0.0.1:1".into(),
        auth: false,
        requests: Arc::new(AtomicU64::new(0)),
        stop: stop2,
        task: stuck,
    });
    let err = call(&w, "serve_stop", json!({})).unwrap_err();
    assert!(msg(&err).contains("was cut off"), "{err}");
}
