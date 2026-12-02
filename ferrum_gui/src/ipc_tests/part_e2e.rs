//! A tiny model end to end through IPC: train here, then (in steps) inspect, generate, cancel a
//! generation and evaluate.

use super::part_e2e_evaluate::{cancel_a_streamed_generation, evaluate};
use super::part_e2e_generate::inspect_and_generate;
use super::{app, call, collect, tmp};
use serde_json::{json, Value};

#[test]
fn tiny_model_train_generate_evaluate_inspect_end_to_end_with_events() {
    let (app, w) = app();
    let progress = collect(&app, "train-progress");
    let done = collect(&app, "train-done");
    let frags = collect(&app, "gen-fragment");
    let dir = tmp("model");
    let corpus = dir.join("c.txt");
    std::fs::write(
        &corpus,
        "the quick brown fox jumps over the lazy dog. ".repeat(60),
    )
    .unwrap();
    let model = dir.join("m.gguf").to_string_lossy().into_owned();

    // Exactly the parameter object app.js sends from the Train tab.
    let r = call(
        &w,
        "train_slm",
        json!({"params": {
            "method": "transformer", "corpusPath": corpus.to_string_lossy(), "modelPath": model,
            "contextLen": 8, "embedDim": 16, "numHeads": 2, "numBlocks": 1, "hiddenDim": 32,
            "epochs": 3, "lr": 0.01, "batchSize": 8, "vocabSize": 300, "seed": 1, "threads": 1,
            "verbose": false, "windowStride": 0, "maxTokens": 0, "weightDecay": 0, "dropout": 0,
            "gradClip": 0, "warmupSteps": 0, "cosineLr": false, "weightTying": false, "qat": true,
            "tokenizerPath": "", "checkpointPath": "", "checkpointEvery": 0, "resume": false,
            "valFraction": 0, "patience": 0
        }}),
    )
    .unwrap();
    assert!(
        r["bytes"].as_u64().unwrap() > 0 && r["modelPath"] == json!(model),
        "{r}"
    );
    assert_eq!(r["tokenizer"], "byte-level BPE");
    assert_eq!(
        progress.lock().unwrap().len(),
        3,
        "one train-progress per epoch"
    );
    assert_eq!(done.lock().unwrap().len(), 1);
    let p: Value = serde_json::from_str(&progress.lock().unwrap()[0]).unwrap();
    assert_eq!(
        (p["epoch"].as_u64(), p["total"].as_u64()),
        (Some(1), Some(3))
    );

    inspect_and_generate(&w, &model, &frags);
    cancel_a_streamed_generation(&w, &model, &frags);
    evaluate(&w, &model, &dir);
    let _ = std::fs::remove_dir_all(dir);
}
