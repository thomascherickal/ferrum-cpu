//! Cancelling a running training job.

use super::support::no_temp_files;
use super::{app, call, collect, msg, tmp, wait_for};
use serde_json::{json, Value};

#[test]
fn a_running_training_job_is_cancelled_saves_a_loadable_model_and_refuses_a_second_start() {
    let (app, w) = app();
    let progress = collect(&app, "train-progress");
    let done = collect(&app, "train-done");
    let dir = tmp("cancel_train");
    let corpus = dir.join("c.txt");
    std::fs::write(
        &corpus,
        "the quick brown fox jumps over the lazy dog. ".repeat(60),
    )
    .unwrap();
    let model = dir.join("m.gguf").to_string_lossy().into_owned();
    let ckpt = dir.join("run.fckp").to_string_lossy().into_owned();
    // Far more epochs than the test will ever wait for: only a cancel ends this run.
    let params = json!({"params": {
        "method": "transformer", "corpusPath": corpus.to_string_lossy(), "modelPath": model,
        "contextLen": 8, "embedDim": 16, "numHeads": 2, "numBlocks": 1, "hiddenDim": 32,
        "epochs": 1_000_000, "lr": 0.01, "batchSize": 8, "vocabSize": 300, "seed": 1, "threads": 1,
        "verbose": false, "checkpointPath": ckpt
    }});
    // Nothing is running yet.
    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "train"})).unwrap(),
        false
    );

    let (w2, p2) = (w.clone(), params.clone());
    let job = std::thread::spawn(move || call(&w2, "train_slm", p2));
    wait_for(&progress, 1);

    // A second training job is refused while the first runs.
    let e = call(&w, "train_slm", params.clone()).unwrap_err();
    assert_eq!(msg(&e), "a training job is already running", "{e}");
    // Other kinds have their own slot, and an unknown kind is a clear error.
    assert!(call(&w, "cancel_job", json!({"kind": "nonsense"})).is_err());
    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "export"})).unwrap(),
        false
    );

    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "train"})).unwrap(),
        true
    );
    let r = job.join().unwrap().unwrap();
    assert_eq!(r["stopped"], true, "{r}");
    assert!(r["stoppedAtStep"].as_u64().unwrap() >= 1, "{r}");
    assert!(r["bytes"].as_u64().unwrap() > 0);
    // The Done event carries the same stopped result.
    wait_for(&done, 1);
    let d: Value = serde_json::from_str(&done.lock().unwrap()[0]).unwrap();
    assert_eq!(
        (d["stopped"].clone(), d["modelPath"].clone()),
        (json!(true), json!(model))
    );
    // The model is complete and loads; the checkpoint was written for a resume; no temp files.
    assert!(ferrum_core::GenerativeSLM::load(&model).is_ok());
    let info = call(&w, "model_info", json!({"path": model})).unwrap();
    assert!(info["bytes"].as_u64().unwrap() > 0);
    assert!(std::fs::metadata(&ckpt).unwrap().len() > 0);
    no_temp_files(&dir);

    // The slot is free again: cancel finds nothing and a fresh job can start.
    assert_eq!(
        call(&w, "cancel_job", json!({"kind": "train"})).unwrap(),
        false
    );
    let again = {
        let mut q = params.clone();
        q["params"]["epochs"] = json!(1);
        call(&w, "train_slm", q).unwrap()
    };
    assert_eq!(again["stopped"], false);
    let _ = std::fs::remove_dir_all(dir);
}
