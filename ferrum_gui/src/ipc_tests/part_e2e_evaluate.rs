//! End to end, steps: cancel a streamed generation, then evaluate (one row, then two with a
//! test file).

use super::{call, wait_for};
use serde_json::json;
use std::sync::{Arc, Mutex};
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn cancel_a_streamed_generation(
    w: &WebviewWindow<MockRuntime>,
    model: &str,
    frags: &Arc<Mutex<Vec<String>>>,
) {
    // cancel_job ends a streamed generation through the engine's cancel flag: the text so far
    // comes back (no unwinding), it is exactly the streamed fragments, and the slot is freed.
    let before = frags.lock().unwrap().len();
    let (w2, m2) = (w.clone(), model.to_string());
    let long = std::thread::spawn(move || {
        call(
            &w2,
            "generate_slm",
            json!({"params": {"modelPath": m2, "seedText": "the ", "numChars": 1_000_000, "temp": 0.8,
                "genSeed": 3, "stream": true, "verbose": false}}),
        )
    });
    wait_for(frags, before + 1);
    assert_eq!(
        call(w, "cancel_job", json!({"kind": "generate"})).unwrap(),
        true
    );
    let part = long.join().unwrap().unwrap();
    let part = part.as_str().unwrap();
    assert!(part.starts_with("the ") && part.chars().count() < 1_000_004);
    let streamed: String = frags.lock().unwrap()[before..]
        .iter()
        .map(|p| serde_json::from_str::<String>(p).unwrap())
        .collect();
    assert_eq!(format!("the {streamed}"), part);
    assert_eq!(
        call(w, "cancel_job", json!({"kind": "generate"})).unwrap(),
        false
    );
}

pub(super) fn evaluate(w: &WebviewWindow<MockRuntime>, model: &str, dir: &std::path::Path) {
    let ev = call(w, "evaluate_slm", json!({"params": {"modelPath": model, "text": "the lazy dog. the quick brown fox.", "textPath": null}})).unwrap();
    let ev = &ev.as_array().unwrap()[0];
    assert!(ev["perplexity"].as_f64().unwrap() > 0.0 && ev["numPredictions"].as_u64().unwrap() > 0);
    // G6: the row carries the CLI's numbers (bits per byte, bytes, seconds) and `eval --json`'s keys,
    // and a test file adds a second row.
    assert!(ev["bitsPerByte"].as_f64().unwrap() > 0.0 && ev["bytes"].as_u64().unwrap() > 0);
    assert_eq!(ev["label"], "held-out");
    let report = ev["report"].as_object().unwrap();
    for k in [
        "perplexity",
        "cross_entropy_nats",
        "bits_per_token",
        "bits_per_byte",
        "tokens",
        "bytes",
        "seconds",
    ] {
        assert!(report.contains_key(k), "{k}");
    }
    let test_file = dir.join("test.txt");
    std::fs::write(&test_file, "the quick brown fox. the lazy dog.").unwrap();
    let pair = call(
        w,
        "evaluate_slm",
        json!({"params": {"modelPath": model, "text": "the lazy dog.", "textPath": null,
        "testPath": test_file.to_string_lossy(), "lossy": true}}),
    )
    .unwrap();
    let labels: Vec<_> = pair
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["label"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(labels, ["held-out", "test"]);
}
