//! `prepare_dataset` through IPC: the job slot and a run here, then (in a step) its errors and
//! estimate.

use super::part_prepare_errors::refuses_bad_paths_and_estimates;
use super::{app, call, collect, msg, tmp, wait_for};
use serde_json::{json, Value};

#[test]
fn prepare_dataset_runs_through_ipc_streams_progress_and_shares_one_job_slot() {
    use crate::infra::jobs::Job;
    use tauri::Manager;
    let (app, w) = app();
    let progress = collect(&app, "prepare-progress");
    let dir = tmp("prepare");
    let docs: Vec<String> = (0..40)
        .map(|i| format!("Story number {i}: once upon a time there was a small fox."))
        .collect();
    let a = dir.join("a.txt");
    std::fs::write(&a, docs.join(ferrum_core::DOC_SEP)).unwrap();
    let out = dir.join("out");
    let body = |extra: Value| {
        let mut p = json!({"inputs": [a.to_string_lossy()], "outDir": out.to_string_lossy(),
            "valFrac": 0.1, "testFrac": 0.1, "seed": 1, "minChars": 5, "maxChars": 0,
            "docSep": ferrum_core::DOC_SEP, "dedup": true, "nfkc": false, "lowercase": false,
            "stripGutenberg": false, "lossy": false});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        json!({"params": p})
    };

    // A job in the same kind's slot refuses a second start; cancel reaches it.
    {
        let state = app.state::<crate::AppState>();
        let held = state.jobs.start(Job::Prepare).unwrap();
        let e = call(&w, "prepare_dataset", body(json!({}))).unwrap_err();
        assert_eq!(msg(&e), "a dataset preparation is already running");
        assert_eq!(
            call(&w, "cancel_job", json!({"kind": "prepare"})).unwrap(),
            true
        );
        assert!(held.cancelled());
    }
    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "prepare"})).unwrap(),
        false
    );
    assert!(!out.exists(), "a refused start writes nothing");

    // The run: camelCase result, files on disk, progress events with the documented keys.
    let r = call(&w, "prepare_dataset", body(json!({}))).unwrap();
    let docs_in = |name: &str| r[name]["documents"].as_u64().unwrap();
    assert_eq!(docs_in("train") + docs_in("val") + docs_in("test"), 40);
    assert_eq!(r["files"], 1);
    assert_eq!(r["rejected"]["duplicate"], 0);
    assert_eq!(r["lossyRepaired"], 0);
    assert_eq!(
        r["manifestPath"],
        out.join("manifest.json").to_string_lossy().as_ref()
    );
    assert!(r["summary"].as_str().unwrap().starts_with("prepared "));
    let train = std::fs::read_to_string(out.join("train.txt")).unwrap();
    assert_eq!(r["train"]["bytes"].as_u64().unwrap(), train.len() as u64);
    // The manifest records the equivalent command line.
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m["args"][0], "--input");
    assert!(m["args"].as_array().unwrap().iter().any(|x| x == "--dedup"));
    wait_for(&progress, 2); // the start of the file and the closing report
    let first: Value = serde_json::from_str(&progress.lock().unwrap()[0]).unwrap();
    for k in [
        "file",
        "files",
        "path",
        "bytesDone",
        "bytesTotal",
        "documents",
    ] {
        assert!(first.get(k).is_some(), "progress lacks {k}: {first}");
    }

    refuses_bad_paths_and_estimates(&w, &dir, &a, &out, &body);
    let _ = std::fs::remove_dir_all(dir);
}
