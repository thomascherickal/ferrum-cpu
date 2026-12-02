//! Token files, step: the pre-flight and the estimates of a token file.

use super::call;
use serde_json::{json, Value};
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn preflight_and_estimates(
    w: &WebviewWindow<MockRuntime>,
    s: &dyn Fn(&str) -> String,
    tk: &Value,
) {
    // The pre-flight: the token file's own vocabulary, no tokenizing time, RAM that does not scale.
    let form = |corpus: &str, tokenizer: &str, vocab: u64| {
        json!({"params": {
        "contextLen": 16, "embedDim": 16, "numHeads": 2, "numBlocks": 2, "hiddenDim": 32,
        "epochs": 2, "batchSize": 8, "vocabSize": vocab, "threads": 1, "corpusPath": corpus,
        "tokenizerPath": tokenizer}})
    };
    let pf = call(
        w,
        "preflight_train",
        form(&s("c.tok.gguf"), &s("tok.gguf"), 512),
    )
    .unwrap();
    assert_eq!(pf["corpus"]["tokens"], tk["tokens"]);
    assert_eq!(pf["corpus"]["documents"], 60);
    assert_eq!(pf["corpus"]["ramScalesWithCorpus"], false);
    assert_eq!(pf["problems"], json!([]));
    let net = ferrum_core::TransformerNet::check_size(
        tk["vocabSize"].as_u64().unwrap() as usize,
        16,
        16,
        32,
        2,
    )
    .unwrap();
    assert_eq!(
        pf["params"], net,
        "the net uses the token file's vocabulary, not the Vocab field"
    );
    assert_eq!(pf["llamaCpp"]["runs"], true);
    let bad = call(w, "preflight_train", form(&s("c.tok.gguf"), "", 0)).unwrap();
    assert_eq!(bad["problems"].as_array().unwrap().len(), 2, "{bad}");
    assert!(call(w, "preflight_train", form(&s("c.txt"), "", 512)).unwrap()["corpus"].is_null());
    // Estimates: Train from tokens has no tokenizing time; Tokenize reads the sizes from disk.
    let est = call(
        w,
        "estimate_job",
        json!({"kind": "train", "params": form(&s("c.tok.gguf"), &s("tok.gguf"), 512)["params"]}),
    )
    .unwrap();
    assert!(est["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n.as_str().unwrap().contains("RAM does not grow")));
    let est = call(
        w,
        "estimate_job",
        json!({"kind": "tokenize", "params": {
        "inputPaths": [s("c.txt")], "outDir": s("c.tok.gguf")}}),
    )
    .unwrap();
    assert!(est["seconds"].as_f64().unwrap() > 0.0 && est["peakRamMb"].as_f64().is_some());
}
