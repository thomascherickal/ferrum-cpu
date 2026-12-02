//! An imported llama GGUF through IPC: inspect and run here, then (in a step) fine-tune, export
//! and evaluate.

use super::part_imported_tune::finetune_export_and_evaluate;
use super::{app, call, collect, tmp};
use serde_json::json;

#[test]
fn imported_gguf_inspect_run_finetune_export_through_ipc() {
    let (app, w) = app();
    let ft_progress = collect(&app, "finetune-progress");
    let export_progress = collect(&app, "export-progress");
    let dir = tmp("llama");
    let src = dir.join("base.gguf").to_string_lossy().into_owned();
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();

    let info = call(&w, "gguf_info", json!({"path": src})).unwrap();
    assert_eq!(
        (info["architecture"].as_str(), info["runnable"].as_bool()),
        (Some("llama"), Some(true))
    );
    assert!(info["paramCount"].as_u64().unwrap() > 0);

    let run = call(
        &w,
        "run_gguf",
        json!({"params": {"modelPath": src, "prompt": "hi", "quant": "int8", "maxNew": 4, "temp": 0.8,
            "genSeed": 3, "ids": null, "force": false, "resume": null, "topK": 0, "topP": 1.0, "repPenalty": 1.0, "raw": true}}),
    )
    .unwrap();
    assert!(run["text"].as_str().unwrap().starts_with("hi"));
    assert!(run["generated"].as_u64().unwrap() <= 4);
    // Greedy (temp 0) is accepted and ignores the seed.
    let greedy = |seed: u64| {
        call(
            &w,
            "run_gguf",
            json!({"params": {"modelPath": src, "prompt": "hi", "quant": "int8", "maxNew": 6, "temp": 0,
                "genSeed": seed, "ids": null, "force": false, "resume": null, "topK": 0, "topP": 1.0, "repPenalty": 1.0, "raw": true}}),
        )
        .unwrap()["text"]
            .clone()
    };
    assert_eq!(greedy(1), greedy(99));

    finetune_export_and_evaluate(&w, &src, &dir, &ft_progress, &export_progress);
    let _ = std::fs::remove_dir_all(dir);
}
