//! The `{ code, message, hint }` error object the UI receives.

use super::{app, call, msg, tmp};
use serde_json::json;

#[test]
fn command_errors_reach_the_ui_as_code_message_and_hint() {
    let (_app, w) = app();
    let dir = tmp("trainerr");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abc ".repeat(50)).unwrap();
    let base = |heads: u64| {
        json!({"params": {
        "method": "transformer", "corpusPath": corpus.to_string_lossy(), "modelPath": dir.join("m.gguf").to_string_lossy(),
        "contextLen": 8, "embedDim": 16, "numHeads": heads, "numBlocks": 1, "hiddenDim": 32, "epochs": 1,
        "lr": 0.01, "batchSize": 4, "vocabSize": 0, "seed": 1, "threads": 1, "verbose": false}})
    };
    // The whole object: exactly these three keys, strings, and a hint that says what to do.
    let e = call(&w, "train_slm", base(3)).unwrap_err();
    assert!(msg(&e).contains("divisible"), "{e}");
    assert_eq!(e["code"], "invalid");
    assert_eq!(e.as_object().unwrap().len(), 3, "{e}");
    assert!(e["hint"].as_str().unwrap().len() > 20, "{e}");
    let mut missing = base(2);
    missing["params"]["corpusPath"] = json!(dir.join("nope.txt").to_string_lossy());
    let e = call(&w, "train_slm", missing).unwrap_err();
    assert!(msg(&e).contains("does not exist"));
    assert_eq!(e["code"], "not_found");
    // A device path is a path error; a command that never produced a message of its own still
    // gets a code from what it says.
    let e = call(&w, "read_text_file", json!({"path": "/dev/zero"})).unwrap_err();
    assert_eq!(e["code"], "path", "{e}");
    let e = call(
        &w,
        "model_info",
        json!({"path": dir.join("c.txt").to_string_lossy()}),
    )
    .unwrap_err();
    assert_eq!(e["code"], "model", "{e}");
    let e = call(&w, "download_text", json!({"url": "ftp://x/y"})).unwrap_err();
    assert_eq!(e["code"], "invalid", "{e}");
    let _ = std::fs::remove_dir_all(dir);
}
