//! Training refusals, character-level training and the saved precision.

use super::fixtures::train_params;
use crate::ipc_tests::{app, call, msg, tmp};
use serde_json::{json, Value};

#[test]
fn train_refuses_bad_forms_and_trains_character_level_with_validation() {
    let (_app, w) = app();
    let dir = tmp("train_errors");
    std::fs::write(dir.join("c.txt"), "abc abd abe ".repeat(60)).unwrap();
    std::fs::write(dir.join("blank.txt"), " \n").unwrap();
    let fails = |corpus: &str, key: &str, v: Value, want: &str| {
        let mut p = train_params(&dir, corpus);
        p["params"][key] = v.clone();
        let e = call(&w, "train_slm", p).unwrap_err();
        assert!(
            msg(&e).contains(want),
            "{key}={v}: wanted {want:?}, got {e}"
        );
    };
    fails("c.txt", "contextLen", json!(0), "context length must be");
    fails("c.txt", "epochs", json!(0), "epochs must be");
    fails("c.txt", "batchSize", json!(0), "batch size must be");
    fails("c.txt", "hiddenDim", json!(0), "hidden width must be");
    fails("c.txt", "lr", json!(0), "learning rate must be");
    fails("c.txt", "numBlocks", json!(0), "transformer blocks must be");
    fails("c.txt", "vocabSize", json!(100), "vocab must be 0");
    fails(
        "c.txt",
        "method",
        json!("mlp"),
        "unknown training method: mlp",
    );
    fails("blank.txt", "epochs", json!(1), "is empty");
    // The engine's own refusal reaches the UI as "training failed".
    fails("c.txt", "valFraction", json!(0.999), "training failed");

    // Character level, with a held-out split: the result says so and a model file exists.
    let mut p = train_params(&dir, "c.txt");
    p["params"]["valFraction"] = json!(0.2);
    let r = call(&w, "train_slm", p).unwrap();
    assert_eq!(r["tokenizer"], "character-level");
    assert!(r["bytes"].as_u64().unwrap() > 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn train_saves_the_chosen_precision_and_refuses_an_unknown_one() {
    let (_app, w) = app();
    let dir = tmp("train_quant");
    std::fs::write(dir.join("c.txt"), "abc abd abe ".repeat(60)).unwrap();
    let mut sizes = vec![];
    // Absent = int8 (what every older caller got), then each value explicitly.
    for (quant, want) in [
        (None, "int8"),
        (Some("f32"), "f32"),
        (Some("int8"), "int8"),
        (Some("int4"), "int4"),
    ] {
        let mut p = train_params(&dir, "c.txt");
        if let Some(q) = quant {
            p["params"]["quant"] = json!(q);
        }
        let r = call(&w, "train_slm", p).unwrap();
        let bytes = std::fs::read(dir.join("m.gguf")).unwrap();
        assert_eq!(ferrum_core::gguf_quant(&bytes).unwrap(), want);
        assert_eq!(r["bytes"].as_u64().unwrap(), bytes.len() as u64);
        sizes.push(bytes.len());
    }
    assert_eq!(sizes[0], sizes[2], "absent and int8 write the same file");
    assert!(sizes[1] > sizes[2] && sizes[2] > sizes[3], "{sizes:?}");
    // An unknown value is refused before anything is trained or written.
    std::fs::remove_file(dir.join("m.gguf")).unwrap();
    let mut p = train_params(&dir, "c.txt");
    p["params"]["quant"] = json!("int2");
    let e = call(&w, "train_slm", p).unwrap_err();
    assert!(
        msg(&e).contains("quant must be int4 | int8 | f32 (got 'int2')"),
        "{e}"
    );
    assert!(!dir.join("m.gguf").exists());
    let _ = std::fs::remove_dir_all(dir);
}
