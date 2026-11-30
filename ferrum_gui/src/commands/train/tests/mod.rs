use super::*;
use crate::ipc_tests::{app, call, msg, tmp};
use serde_json::{json, Value};

/// The fields the Train tab always sends; everything else takes its default.
fn required() -> Value {
    json!({
        "method": "transformer", "corpusPath": "c.txt", "modelPath": "m.gguf",
        "contextLen": 8, "embedDim": 8, "numHeads": 2, "numBlocks": 1, "hiddenDim": 16,
        "epochs": 1, "lr": 0.01, "batchSize": 4, "vocabSize": 0, "seed": 1, "threads": 1,
        "verbose": false
    })
}

fn params(extra: Value) -> TrainParams {
    let mut v = required();
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    serde_json::from_value(v).unwrap()
}

mod part_a;
mod part_b;
mod part_c;
