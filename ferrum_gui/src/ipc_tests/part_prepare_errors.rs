//! `prepare_dataset`, step: the errors a user meets and the estimate for the same inputs.

use super::{call, msg};
use serde_json::{json, Value};
use std::path::Path;
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn refuses_bad_paths_and_estimates(
    w: &WebviewWindow<MockRuntime>,
    dir: &Path,
    a: &Path,
    out: &Path,
    body: &dyn Fn(Value) -> Value,
) {
    // Errors reach the UI as plain strings in the GUI's words; a bad path never runs.
    let bad = dir.join("bad.txt");
    std::fs::write(&bad, b"text \xff more").unwrap();
    let e = call(
        w,
        "prepare_dataset",
        body(json!({"inputs": [bad.to_string_lossy()]})),
    )
    .unwrap_err();
    assert!(msg(&e).contains("invalid UTF-8 at byte 5"), "{e}");
    assert!(msg(&e).contains(&*bad.to_string_lossy()), "{e}");
    let e = call(
        w,
        "prepare_dataset",
        body(json!({"inputs": ["/proc/cpuinfo"]})),
    )
    .unwrap_err();
    assert!(msg(&e).contains("not allowed"), "{e}");
    let e = call(
        w,
        "prepare_dataset",
        body(json!({"outDir": "/proc/prepared"})),
    )
    .unwrap_err();
    assert!(msg(&e).contains("not allowed"), "{e}");
    assert!(
        call(w, "prepare_dataset", json!({"params": {"outDir": "x"}})).is_err(),
        "inputs are required"
    );
    // The estimate takes the same list and reads its size from disk.
    let est = call(
        w,
        "estimate_job",
        json!({"kind": "prepare", "params": {
        "inputPaths": [a.to_string_lossy()], "outDir": out.to_string_lossy()}}),
    )
    .unwrap();
    assert!(est["seconds"].as_f64().unwrap() > 0.0 && est["peakRamMb"].as_f64().is_some());
}
