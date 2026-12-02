//! Imported GGUF, step: fine-tune, estimate, export and evaluate with and without the checkpoint.

use super::call;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn finetune_export_and_evaluate(
    w: &WebviewWindow<MockRuntime>,
    src: &str,
    dir: &std::path::Path,
    ft_progress: &Arc<Mutex<Vec<String>>>,
    export_progress: &Arc<Mutex<Vec<String>>>,
) {
    let ckpt = dir.join("tuned.flck").to_string_lossy().into_owned();
    let corpus = dir.join("c.txt");
    std::fs::write(
        &corpus,
        "hi abc hi abc hi abc hi abc hi abc hi abc hi abc hi abc ",
    )
    .unwrap();
    let ft = call(
        w,
        "finetune_gguf",
        json!({"params": {"modelPath": src, "corpusPath": corpus.to_string_lossy(), "outPath": ckpt, "epochs": 2,
            "lr": 0.001, "batchSize": 2, "seqLen": 8, "warmup": 0, "clip": 1.0, "weightDecay": 0, "dropout": 0,
            "qat": false, "seed": 1, "threads": 1, "resume": null, "force": false, "verbose": false}}),
    )
    .unwrap();
    assert_eq!(ft["epochs"], 2);
    assert!(std::fs::metadata(&ckpt).unwrap().len() > 0);
    assert_eq!(ft_progress.lock().unwrap().len(), 2);

    // The fine-tune estimate is computed from this real header and checkpoint.
    let est = call(w, "estimate_job", json!({"kind": "gguf_finetune", "params": {
        "modelPath": src, "corpusPath": corpus.to_string_lossy(), "epochs": 2, "batchSize": 2, "seqLen": 8, "threads": 1}})).unwrap();
    assert!(est["seconds"].as_f64().is_some());

    let out = dir.join("out.gguf").to_string_lossy().into_owned();
    let ex = call(
        w,
        "export_gguf",
        json!({"params": {"modelPath": src, "outPath": out, "quant": "f32", "resume": ckpt, "force": false, "verbose": false}}),
    )
    .unwrap();
    assert!(
        ex["bytes"].as_u64().unwrap() > 0 && ex["tensorSummary"].as_str().unwrap().contains("F32")
    );
    // G6: the Evaluate tab scores the imported model, with and without the fine-tune checkpoint.
    let held = dir.join("held.txt");
    std::fs::write(&held, "hi abc hi abc hi abc hi abc hi abc hi abc").unwrap();
    let eval_gguf = |resume: Value| {
        call(
            w,
            "evaluate_slm",
            json!({"params": {"modelPath": src, "text": null, "textPath": held.to_string_lossy(),
                "quant": "f32", "ctx": 0, "resume": resume, "force": false}}),
        )
        .unwrap()[0]
            .clone()
    };
    let base = eval_gguf(json!(null));
    let tuned = eval_gguf(json!(ckpt));
    assert_eq!(base["uniformBaseline"], 32.0);
    assert!(base["perplexity"].as_f64().unwrap().is_finite());
    assert_ne!(
        base["crossEntropy"], tuned["crossEntropy"],
        "the checkpoint changes the weights"
    );
    let phases = export_progress.lock().unwrap().join("|");
    assert!(phases.contains("applying"), "{phases}");
}
