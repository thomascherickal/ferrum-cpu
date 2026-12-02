//! The Ollama / LM Studio export through IPC with fake tools: preview, the job slot and a run
//! here, then (in a step) Modelfile-only, LM Studio and the errors.

use super::part_runtime_export_more::modelfile_only_lmstudio_and_errors;
use super::{app, call, msg, tmp};
use serde_json::{json, Value};

#[test]
fn runtime_export_runs_through_ipc_with_fake_tools_and_shares_one_job_slot() {
    use crate::infra::jobs::Job;
    use std::os::unix::fs::PermissionsExt;
    use tauri::Manager;
    let (app, w) = app();
    let dir = tmp("runtime");
    let mut b = ferrum_core::GgufBuilder::new();
    b.meta(
        "general.architecture",
        ferrum_core::MetaValue::String("gpt2".into()),
    );
    b.meta("gpt2.context_length", ferrum_core::MetaValue::U32(32));
    let model = dir.join("m.gguf");
    std::fs::write(&model, b.into_bytes()).unwrap();
    let script = |name: &str, body: &str| {
        let p = dir.join(name);
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p.to_string_lossy().into_owned()
    };
    let ran = dir.join("ran");
    let ollama = script(
        "ollama",
        &format!("echo \"$@\" > {}; echo made", ran.display()),
    );
    let form = |target: &str, extra: Value| {
        let mut p = json!({"modelPath": model.to_string_lossy(), "target": target, "name": "ferrum-x",
            "repo": "", "bin": ollama, "modelfileOut": ""});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        json!({"params": p})
    };

    // Preview: the exact Modelfile and command, nothing started.
    let pv = call(&w, "preview_runtime_export", form("ollama", json!({}))).unwrap();
    assert_eq!(pv["ran"], false);
    assert!(pv["modelfile"]
        .as_str()
        .unwrap()
        .contains("PARAMETER num_ctx 32"));
    assert!(pv["commands"][0]
        .as_str()
        .unwrap()
        .contains("create ferrum-x -f"));
    assert_eq!(pv["tool"], json!(ollama));
    assert!(!ran.exists());

    // A held slot refuses a second start; cancel_job knows the kind.
    {
        let state = app.state::<crate::AppState>();
        let held = state.jobs.start(Job::RuntimeExport).unwrap();
        let e = call(&w, "export_to_runtime", form("ollama", json!({}))).unwrap_err();
        assert_eq!(msg(&e), "an Ollama / LM Studio export is already running");
        assert_eq!(
            call(&w, "cancel_job", json!({"kind": "runtime_export"})).unwrap(),
            true
        );
        assert!(held.cancelled());
    }
    assert!(!ran.exists());

    // The run: camelCase result, the fake tool was started with the shown command.
    let r = call(&w, "export_to_runtime", form("ollama", json!({}))).unwrap();
    assert_eq!(
        (r["ran"].clone(), r["target"].clone()),
        (json!(true), json!("ollama"))
    );
    assert_eq!(r["output"].as_str().unwrap().trim(), "made");
    assert!(std::fs::read_to_string(&ran)
        .unwrap()
        .starts_with("create ferrum-x -f "));
    assert_eq!(r["modelfile"], pv["modelfile"]);
    modelfile_only_lmstudio_and_errors(&w, &dir, &ran, &form, &script);
    let _ = std::fs::remove_dir_all(dir);
}
