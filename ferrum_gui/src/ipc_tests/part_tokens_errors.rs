//! Token files, steps: the corpus, the refused trains, and one tokenize job at a time.

use super::{call, msg};
use serde_json::{json, Value};
use std::path::Path;
use tauri::test::MockRuntime;
use tauri::{App, WebviewWindow};

/// 60 short documents drawn from a small vocabulary by a fixed LCG.
pub(super) fn corpus_docs() -> Vec<String> {
    let words: Vec<&str> =
        "the cat dog sat ran on a mat log hill and then it saw big small red old"
            .split(' ')
            .collect();
    let mut state = 12345u64;
    let mut next = move |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    (0..60)
        .map(|_| {
            let body: Vec<&str> = (0..8 + next(7)).map(|_| words[next(words.len())]).collect();
            format!("{}.", body.join(" "))
        })
        .collect()
}

pub(super) fn refused_token_trains(
    dir: &Path,
    s: &dyn Fn(&str) -> String,
    train: &dyn Fn(&str, &str, Value) -> Result<Value, Value>,
) {
    // The errors a user meets, in the tab's words.
    let e = train(&s("c.tok.gguf"), &s("x.gguf"), json!({"tokenizerPath": ""})).unwrap_err();
    assert!(msg(&e).contains("needs the Tokenizer file field"), "{e}");
    let e = train(&s("c.tok.gguf"), &s("x.gguf"), json!({"vocabSize": 0})).unwrap_err();
    assert!(msg(&e).contains("Vocab 0 (character-level)"), "{e}");
    // Another tokenizer than the one the file was made with.
    let other =
        ferrum_core::ByteBpeTokenizer::train("something else entirely, with other words", 280)
            .unwrap();
    std::fs::write(dir.join("other.gguf"), other.to_gguf_bytes()).unwrap();
    let e = train(
        &s("c.tok.gguf"),
        &s("x.gguf"),
        json!({"tokenizerPath": s("other.gguf")}),
    )
    .unwrap_err();
    assert!(msg(&e).contains("is not the tokenizer"), "{e}");
    assert!(!dir.join("x.gguf").exists());
}

pub(super) fn one_tokenize_job_at_a_time(
    app: &App<MockRuntime>,
    w: &WebviewWindow<MockRuntime>,
    dir: &Path,
    s: &dyn Fn(&str) -> String,
) {
    use crate::infra::jobs::Job;
    use tauri::Manager;
    // One tokenize job at a time; cancel_job knows the kind.
    let st = app.state::<crate::AppState>();
    let held = st.jobs.start(Job::Tokenize).unwrap();
    let e = call(
        w,
        "tokenize_corpus",
        json!({"params": {"input": s("c.txt"),
        "tokenizerPath": s("tok.gguf"), "outPath": s("again.tok.gguf")}}),
    )
    .unwrap_err();
    assert_eq!(msg(&e), "a tokenizing job is already running");
    assert_eq!(
        call(w, "cancel_job", json!({"kind": "tokenize"})).unwrap(),
        true
    );
    assert!(held.cancelled() && !dir.join("again.tok.gguf").exists());
}
