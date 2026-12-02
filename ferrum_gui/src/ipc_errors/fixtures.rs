//! The parameter objects the failure-path tests start from.

use serde_json::{json, Value};

pub(super) fn ft_params(dir: &std::path::Path, model: &str, corpus: &str, out: &str) -> Value {
    json!({"params": {
        "modelPath": dir.join(model), "corpusPath": dir.join(corpus), "outPath": dir.join(out),
        "epochs": 1, "lr": 0.001, "batchSize": 2, "seqLen": 8, "warmup": 0, "clip": 1.0,
        "weightDecay": 0, "dropout": 0, "qat": false, "seed": 1, "threads": 1, "resume": null,
        "force": false, "verbose": false}})
}

pub(super) fn train_params(dir: &std::path::Path, corpus: &str) -> Value {
    json!({"params": {
        "method": "transformer", "corpusPath": dir.join(corpus), "modelPath": dir.join("m.gguf"),
        "contextLen": 8, "embedDim": 16, "numHeads": 2, "numBlocks": 1, "hiddenDim": 32,
        "epochs": 1, "lr": 0.01, "batchSize": 4, "vocabSize": 0, "seed": 1, "threads": 1,
        "verbose": false}})
}

pub(super) fn run_params(model: &std::path::Path, extra: Value) -> Value {
    let mut p = json!({"params": {"modelPath": model, "prompt": "hi", "quant": "f32", "maxNew": 3,
        "temp": 0, "genSeed": 1, "ids": null, "force": false, "resume": null, "raw": true}});
    for (k, v) in extra.as_object().unwrap() {
        p["params"][k] = v.clone();
    }
    p
}
