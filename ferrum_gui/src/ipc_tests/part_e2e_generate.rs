//! End to end, step: inspect the trained model, estimate from it and generate (streamed, again
//! with the same seed, greedy with every sampling control, and a refused temperature).

use super::{call, msg};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn inspect_and_generate(
    w: &WebviewWindow<MockRuntime>,
    model: &str,
    frags: &Arc<Mutex<Vec<String>>>,
) {
    // Inspect, estimate from the real file, generate (streamed), evaluate.
    let info = call(w, "model_info", json!({"path": model})).unwrap();
    // A tiny corpus supplies fewer merges than the 300 requested.
    assert!(
        info["tokenizer"]
            .as_str()
            .unwrap()
            .starts_with("byte-level BPE ("),
        "{info}"
    );
    let est = call(
        w,
        "estimate_job",
        json!({"kind": "generate", "params": {"modelPath": model, "numChars": 100}}),
    )
    .unwrap();
    assert!(est["seconds"].as_f64().unwrap() > 0.0 && est["peakRamMb"].as_f64().unwrap() > 0.0);

    let out = call(
        w,
        "generate_slm",
        json!({"params": {"modelPath": model, "seedText": "the quick", "numChars": 40, "temp": 0.8, "genSeed": 7, "stream": true, "verbose": false}}),
    )
    .unwrap();
    let out = out.as_str().unwrap();
    assert!(out.starts_with("the quick"));
    let streamed: String = frags
        .lock()
        .unwrap()
        .iter()
        .map(|p| serde_json::from_str::<String>(p).unwrap())
        .collect();
    assert_eq!(
        format!("the quick{streamed}"),
        out,
        "fragments reassemble to the returned text"
    );
    // Same gen seed, same text (determinism through the whole IPC path).
    let again = call(
        w,
        "generate_slm",
        json!({"params": {"modelPath": model, "seedText": "the quick", "numChars": 40, "temp": 0.8, "genSeed": 7, "stream": false, "verbose": false}}),
    )
    .unwrap();
    assert_eq!(again.as_str().unwrap(), out);

    // G7: greedy (temp 0) with every sampling control, through the IPC path; the seed is irrelevant.
    let greedy = |seed: u64, stop: Value| {
        call(
            w,
            "generate_slm",
            json!({"params": {"modelPath": model, "seedText": "the ", "numChars": 40, "temp": 0, "genSeed": seed,
                "stream": false, "verbose": false, "topK": 5, "topP": 0.9, "repPenalty": 1.1, "maxTokens": 12, "stop": stop}}),
        )
        .unwrap()
    };
    let g1 = greedy(1, json!([]));
    assert_eq!(g1, greedy(2, json!([])), "temp 0 ignores the seed");
    assert!(g1.as_str().unwrap().starts_with("the "));
    let bad = call(
        w,
        "generate_slm",
        json!({"params": {"modelPath": model, "seedText": "x", "numChars": 4, "temp": -1, "genSeed": 1, "stream": false, "verbose": false}}),
    )
    .unwrap_err();
    assert!(msg(&bad).contains("temperature"), "{bad}");
}
