//! GGUF info and runs for files without a tokenizer and with instruct templates.

use super::fixtures::run_params;
use crate::ipc_tests::{app, call, msg, tmp};
use crate::test_support::Tiny;
use serde_json::json;

#[test]
fn gguf_info_and_run_cover_files_without_a_tokenizer_and_instruct_templates() {
    let (_app, w) = app();
    let dir = tmp("gguf_run");
    let write = |name: &str, bytes: Vec<u8>| {
        std::fs::write(dir.join(name), bytes).unwrap();
        dir.join(name)
    };
    // An architecture Ferrum cannot run, with no tokenizer: described, not runnable.
    let mut b = ferrum_core::GgufBuilder::new();
    b.meta(
        "general.architecture",
        ferrum_core::MetaValue::String("mamba".into()),
    );
    let mamba = write("mamba.gguf", b.into_bytes());
    let info = call(&w, "gguf_info", json!({"path": mamba})).unwrap();
    assert_eq!(info["runnable"], false);
    assert!(
        info["note"]
            .as_str()
            .unwrap()
            .contains("'mamba' is not runnable"),
        "{info}"
    );
    assert_eq!(info["tokenizer"], "none in file (use token IDs)");

    // Without a tokenizer a run needs token ids, and answers with ids.
    let bare = write(
        "bare.gguf",
        Tiny {
            tok_count: Some(0),
            ..Tiny::default()
        }
        .build(),
    );
    let e = call(&w, "run_gguf", run_params(&bare, json!({}))).unwrap_err();
    assert!(msg(&e).contains("no tokenizer"), "{e}");
    let e = call(&w, "run_gguf", run_params(&bare, json!({"ids": "x y"}))).unwrap_err();
    assert!(msg(&e).contains("empty prompt"), "{e}");
    let r = call(
        &w,
        "run_gguf",
        run_params(&bare, json!({"ids": "1 2 junk 3"})),
    )
    .unwrap();
    assert_eq!(r["promptTokens"], 3);
    let ids: Vec<&str> = r["text"].as_str().unwrap().split(' ').collect();
    assert_eq!(ids.len() as u64, r["generated"].as_u64().unwrap());
    assert!(ids.iter().all(|i| i.parse::<usize>().is_ok()), "{r}");

    // An instruct template wraps the prompt and adds the template's stop token.
    let chat = write(
        "chat.gguf",
        Tiny {
            chat_template: Some("<|im_start|>user {{ prompt }}<|im_end|>"),
            pieces: &[(10, "<|im_start|>"), (11, "<|im_end|>")],
            ..Tiny::default()
        }
        .build(),
    );
    let raw = call(&w, "run_gguf", run_params(&chat, json!({}))).unwrap();
    let wrapped = call(&w, "run_gguf", run_params(&chat, json!({"raw": false}))).unwrap();
    assert!(
        wrapped["promptTokens"].as_u64() > raw["promptTokens"].as_u64(),
        "{raw} {wrapped}"
    );
    let _ = std::fs::remove_dir_all(dir);
}
