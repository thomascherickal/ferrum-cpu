//! Cancelling a running fine-tune and resuming its checkpoint.

use super::support::no_temp_files;
use super::{app, call, collect, msg, tmp, wait_for};
use serde_json::json;

#[test]
fn a_running_finetune_is_cancelled_and_its_checkpoint_resumes() {
    let (app, w) = app();
    let progress = collect(&app, "finetune-progress");
    let dir = tmp("cancel_ft");
    let src = dir.join("base.gguf").to_string_lossy().into_owned();
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();
    let corpus = dir.join("c.txt");
    std::fs::write(
        &corpus,
        "hi abc hi abc hi abc hi abc hi abc hi abc ".repeat(4),
    )
    .unwrap();
    let ckpt = dir.join("tuned.flck").to_string_lossy().into_owned();
    let params = json!({"params": {"modelPath": src, "corpusPath": corpus.to_string_lossy(), "outPath": ckpt,
        "epochs": 1_000_000, "lr": 0.001, "batchSize": 2, "seqLen": 8, "warmup": 0, "clip": 1.0, "weightDecay": 0,
        "dropout": 0, "qat": false, "seed": 1, "threads": 1, "resume": null, "force": false, "verbose": false}});
    let (w2, p2) = (w.clone(), params.clone());
    let job = std::thread::spawn(move || call(&w2, "finetune_gguf", p2));
    wait_for(&progress, 1);
    let e = call(&w, "finetune_gguf", params.clone()).unwrap_err();
    assert_eq!(msg(&e), "a fine-tuning job is already running");
    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "finetune"})).unwrap(),
        true
    );
    let r = job.join().unwrap().unwrap();
    assert_eq!(r["stopped"], true, "{r}");
    assert!(r["epochs"].as_u64().unwrap() >= 1 && r["steps"].as_u64().unwrap() >= 1);
    assert!(std::fs::metadata(&ckpt).unwrap().len() > 0);
    no_temp_files(&dir);
    // The stopped checkpoint overlays on the base model (a resume) and runs.
    let run = call(
        &w,
        "run_gguf",
        json!({"params": {"modelPath": src, "prompt": "hi", "quant": "f32", "maxNew": 3, "temp": 0, "genSeed": 1,
            "ids": null, "force": false, "resume": ckpt, "raw": true}}),
    )
    .unwrap();
    assert!(run["text"].as_str().unwrap().starts_with("hi"));
    assert_eq!(run["stopped"], false);
    let _ = std::fs::remove_dir_all(dir);
}
