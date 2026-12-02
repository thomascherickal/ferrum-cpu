//! Token files through IPC: tokenize and train from text and from tokens here, then (in steps)
//! the refusals, the pre-flight and estimates, and the job slot.

use super::part_tokens_errors::{corpus_docs, one_tokenize_job_at_a_time, refused_token_trains};
use super::part_tokens_preflight::preflight_and_estimates;
use super::{app, call, collect, tmp, wait_for};
use serde_json::{json, Value};

/// The same tiny model from text and from a token file made by the GUI's Tokenize action:
/// byte-identical model files (so the same sha256), the Train tab accepting the token file
/// as its corpus, and the pre-flight and estimates describing it.
#[test]
fn training_from_a_token_file_equals_training_from_text_and_tokenizing_runs_through_ipc() {
    let (app, w) = app();
    let progress = collect(&app, "tokenize-progress");
    let dir = tmp("tokens");
    let docs = corpus_docs();
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, docs.join(ferrum_core::DOC_SEP)).unwrap();
    let s = |n: &str| dir.join(n).to_string_lossy().into_owned();
    let train = |input: &str, model: &str, extra: Value| {
        let mut p = json!({"method": "transformer", "corpusPath": input, "modelPath": model,
            "contextLen": 16, "embedDim": 16, "numHeads": 2, "numBlocks": 2, "hiddenDim": 32,
            "epochs": 2, "lr": 0.01, "batchSize": 8, "vocabSize": 300, "seed": 1337, "threads": 1,
            "verbose": false, "tokenizerPath": s("tok.gguf")});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        call(&w, "train_slm", json!({"params": p}))
    };

    // A first run creates the tokenizer; then text and tokens train with it reused.
    train(&s("c.txt"), &s("seed.gguf"), json!({"epochs": 1})).unwrap();
    let from_text = train(&s("c.txt"), &s("text.gguf"), json!({})).unwrap();
    let tk = call(
        &w,
        "tokenize_corpus",
        json!({"params": {"input": s("c.txt"),
        "tokenizerPath": s("tok.gguf"), "outPath": s("c.tok.gguf")}}),
    )
    .unwrap();
    assert!(tk["tokens"].as_u64().unwrap() > 100 && tk["documents"] == 60 && tk["files"] == 1);
    assert_eq!(tk["vocabSize"], from_text["outputDim"]);
    assert!(tk["summary"].as_str().unwrap().starts_with("tokenized "));
    wait_for(&progress, 1);
    let first: Value = serde_json::from_str(&progress.lock().unwrap()[0]).unwrap();
    for k in ["file", "files", "path", "bytesDone", "bytesTotal", "tokens"] {
        assert!(first.get(k).is_some(), "progress lacks {k}: {first}");
    }
    let from_tokens = train(&s("c.tok.gguf"), &s("tokens.gguf"), json!({})).unwrap();
    let (a, b) = (
        std::fs::read(dir.join("text.gguf")).unwrap(),
        std::fs::read(dir.join("tokens.gguf")).unwrap(),
    );
    assert_eq!(
        slm_cli::hash::sha256_hex(&a),
        slm_cli::hash::sha256_hex(&b),
        "a token file trains the same model as the text it came from"
    );
    assert_eq!(a, b);
    assert_eq!(from_tokens["tokenizer"], "byte-level BPE");
    assert_eq!(from_tokens["finalLoss"], from_text["finalLoss"]);
    // Validation works from a token file too (the tail of the tokens is held out).
    let v = train(
        &s("c.tok.gguf"),
        &s("val.gguf"),
        json!({"valFraction": 0.2, "patience": 1}),
    )
    .unwrap();
    assert!(v["bytes"].as_u64().unwrap() > 0);

    refused_token_trains(&dir, &s, &train);
    preflight_and_estimates(&w, &s, &tk);
    one_tokenize_job_at_a_time(&app, &w, &dir, &s);
    let _ = std::fs::remove_dir_all(dir);
}
