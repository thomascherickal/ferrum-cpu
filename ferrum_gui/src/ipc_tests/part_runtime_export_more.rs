//! Runtime export, step: write the Modelfile only, export to LM Studio, and the errors a user
//! would meet.

use super::{call, msg};
use serde_json::{json, Value};
use std::path::Path;
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn modelfile_only_lmstudio_and_errors(
    w: &WebviewWindow<MockRuntime>,
    dir: &Path,
    ran: &Path,
    form: &dyn Fn(&str, Value) -> Value,
    script: &dyn Fn(&str, &str) -> String,
) {
    // Write the Modelfile only.
    let out = dir.join("o.Modelfile");
    std::fs::remove_file(ran).unwrap();
    let r = call(
        w,
        "export_to_runtime",
        form("ollama", json!({"modelfileOut": out.to_string_lossy()})),
    )
    .unwrap();
    assert_eq!(r["ran"], false);
    assert_eq!(
        std::fs::read_to_string(&out).unwrap(),
        r["modelfile"].as_str().unwrap()
    );
    assert!(!ran.exists());
    // LM Studio, and the errors a user would meet.
    let lms = script("lms", "case \"$1\" in ls) echo '[{\"modelKey\":\"ferrum/m\",\"path\":\"ferrum/m/m.gguf\"}]';; esac");
    let r = call(
        w,
        "export_to_runtime",
        form("lmstudio", json!({"bin": lms})),
    )
    .unwrap();
    assert_eq!(r["key"], "ferrum/m");
    let e = call(
        w,
        "export_to_runtime",
        form("ollama", json!({"name": "-rf"})),
    )
    .unwrap_err();
    assert!(msg(&e).contains("not a usable model name"), "{e}");
    let e = call(w, "preview_runtime_export", form("other", json!({}))).unwrap_err();
    assert!(
        e.to_string().contains("other") || e.to_string().contains("variant"),
        "{e}"
    );
}
