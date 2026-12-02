//! Hardware, estimate and pre-flight answers through IPC.

use super::{app, call, tmp};
use serde_json::json;

#[test]
fn hardware_info_and_system_stats_answer_through_ipc() {
    let (_app, w) = app();
    let hw = call(&w, "hardware_info", json!({})).unwrap();
    assert!(hw["logicalCores"].as_u64().unwrap() >= 1);
    assert!(hw["gpus"].is_array());
    let s = call(&w, "system_stats", json!({})).unwrap();
    assert_eq!(s["available"], true);
    assert!(s["memTotal"].as_u64().unwrap() > 0);
}

#[test]
fn estimate_job_takes_the_ui_argument_shape_and_returns_camel_case() {
    let (_app, w) = app();
    let e = call(
        &w,
        "estimate_job",
        json!({"kind": "train", "params": {
            "contextLen": 16, "embedDim": 32, "numHeads": 4, "numBlocks": 2, "hiddenDim": 64,
            "epochs": 3, "batchSize": 16, "vocabSize": 0, "threads": 0, "windowStride": 0,
            "maxTokens": 0, "valFraction": 0.0, "corpusPath": ""
        }}),
    )
    .unwrap();
    assert_eq!(e["kind"], "train");
    assert!(e["seconds"].as_f64().unwrap() > 0.0);
    assert_eq!(e["usesGpu"], false);
    assert!(e["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n.as_str().unwrap().contains("Corpus not found")));
    // An unknown job kind is a clear deserialization error, not a panic.
    let err = call(
        &w,
        "estimate_job",
        json!({"kind": "nonsense", "params": {}}),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("nonsense") || err.to_string().contains("variant"),
        "{err}"
    );
    // Missing kind.
    assert!(call(&w, "estimate_job", json!({"params": {}})).is_err());
}

#[test]
fn preflight_train_takes_the_ui_argument_shape_and_answers_in_camel_case() {
    let (_app, w) = app();
    let dir = tmp("preflight");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "the quick brown fox. ".repeat(500)).unwrap();
    let form = |vocab: u64, heads: u64| {
        json!({"params": {
            "contextLen": 16, "embedDim": 32, "numHeads": heads, "numBlocks": 2, "hiddenDim": 64,
            "epochs": 3, "batchSize": 16, "vocabSize": vocab, "threads": 0, "windowStride": 0,
            "maxTokens": 0, "valFraction": 0.0, "corpusPath": corpus.to_string_lossy()
        }})
    };
    let pf = call(&w, "preflight_train", form(512, 4)).unwrap();
    // 512x32 embeddings, 16x32 positions, two blocks, final norm and head: the engine's count.
    let want = ferrum_core::TransformerNet::check_size(512, 16, 32, 64, 2).unwrap();
    assert_eq!(pf["params"], want);
    assert!(pf["peakRamMb"].as_f64().unwrap() > 0.0);
    assert_eq!(pf["llamaCpp"]["runs"], true);
    assert_eq!(pf["problems"], json!([]));
    assert!(pf["ramAvailableMb"].as_f64().unwrap() > 0.0, "{pf}");
    // Character level: valid, but not portable.
    let chars = call(&w, "preflight_train", form(0, 4)).unwrap();
    assert_eq!(chars["llamaCpp"]["runs"], false);
    assert!(chars["params"].as_u64().is_some());
    // An invalid form lists the problem and gives no numbers.
    let bad = call(&w, "preflight_train", form(512, 3)).unwrap();
    assert!(
        bad["problems"][0].as_str().unwrap().contains("divisible"),
        "{bad}"
    );
    assert!(bad["params"].is_null());
    // The UI also sends it before the form is filled in.
    assert!(call(&w, "preflight_train", json!({"params": {}})).is_ok());
    let _ = std::fs::remove_dir_all(dir);
}
