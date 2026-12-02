//! The helpers every IPC test stands on: a mock app, a call, and event collectors.

use crate::configure;
use serde_json::Value;
use std::sync::{Arc, Mutex};
use tauri::ipc::{CallbackFn, InvokeBody, InvokeResponseBody};
use tauri::test::{mock_builder, mock_context, noop_assets, INVOKE_KEY};
use tauri::webview::InvokeRequest;
use tauri::{App, Listener, WebviewWindow, WebviewWindowBuilder};

pub(crate) fn app() -> (
    App<tauri::test::MockRuntime>,
    WebviewWindow<tauri::test::MockRuntime>,
) {
    let app = configure(mock_builder())
        .build(mock_context(noop_assets()))
        .expect("mock app");
    let w = WebviewWindowBuilder::new(&app, "main", Default::default())
        .build()
        .expect("mock window");
    (app, w)
}

pub(crate) fn call(
    w: &WebviewWindow<tauri::test::MockRuntime>,
    cmd: &str,
    body: Value,
) -> Result<Value, Value> {
    tauri::test::get_ipc_response(
        w,
        InvokeRequest {
            cmd: cmd.into(),
            callback: CallbackFn(0),
            error: CallbackFn(1),
            url: "tauri://localhost".parse().unwrap(),
            body: InvokeBody::Json(body),
            headers: Default::default(),
            invoke_key: INVOKE_KEY.to_string(),
        },
    )
    .map(|r| match r {
        InvokeResponseBody::Json(s) => serde_json::from_str(&s).unwrap(),
        InvokeResponseBody::Raw(_) => unreachable!(),
    })
}

/// The text of a failed command: errors reach the webview as `{ code, message, hint }`.
pub(crate) fn msg(e: &Value) -> &str {
    e["message"]
        .as_str()
        .expect("an error object with a message")
}

pub(crate) fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_ipc_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Collect the payloads of one event for the rest of the test.
pub(crate) fn collect(app: &App<tauri::test::MockRuntime>, event: &str) -> Arc<Mutex<Vec<String>>> {
    let got = Arc::new(Mutex::new(Vec::new()));
    let sink = got.clone();
    app.listen(event, move |e| {
        sink.lock().unwrap().push(e.payload().to_string())
    });
    got
}

/// Block until `got` holds `n` payloads (a job that never reports fails the test, not hangs it).
pub(crate) fn wait_for(got: &Arc<Mutex<Vec<String>>>, n: usize) {
    let t0 = std::time::Instant::now();
    while got.lock().unwrap().len() < n {
        assert!(
            t0.elapsed().as_secs() < 120,
            "no event arrived within 120 s"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

pub(super) fn no_temp_files(dir: &std::path::Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".tmp") && !name.ends_with(".part"),
            "{name}"
        );
    }
}
