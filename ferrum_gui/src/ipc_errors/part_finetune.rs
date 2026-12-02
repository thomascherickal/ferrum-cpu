//! Fine-tune refusals: bad parameters, then (in steps) bad models, corpora and checkpoints.

use super::fixtures::ft_params;
use super::part_finetune_models::refuses_bad_models;
use super::part_finetune_resume::resumes_from_its_own_checkpoint;
use crate::ipc_tests::{app, call, msg, tmp};
use crate::test_support::Tiny;
use serde_json::{json, Value};

#[test]
fn finetune_refuses_bad_input_and_resumes_from_its_own_checkpoint() {
    let (_app, w) = app();
    let dir = tmp("ft_errors");
    let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
    write("base.gguf", &Tiny::default().build());
    write(
        "corpus.txt",
        "hi abc hi abc hi abc hi abc hi abc hi abc ".as_bytes(),
    );
    let fails = |params: Value, want: &str| {
        let e = call(&w, "finetune_gguf", params).unwrap_err();
        assert!(msg(&e).contains(want), "wanted {want:?}, got {e}");
    };
    let with = |key: &str, v: Value| {
        let mut p = ft_params(&dir, "base.gguf", "corpus.txt", "out.flck");
        p["params"][key] = v;
        p
    };
    fails(
        with("resume", json!(dir.join("none.flck"))),
        "resume checkpoint path",
    );
    fails(with("epochs", json!(0)), "epochs must be");
    fails(with("lr", json!(0)), "learning rate");

    refuses_bad_models(&dir, &write, &fails);
    refuses_bad_corpora(&dir, &write, &fails);
    resumes_from_its_own_checkpoint(&w, &dir, &write, &fails);
    let _ = std::fs::remove_dir_all(dir);
}

/// Step: corpora that cannot be read, are blank or too short, and an unwritable output.
fn refuses_bad_corpora(
    dir: &std::path::Path,
    write: &dyn Fn(&str, &[u8]),
    fails: &dyn Fn(Value, &str),
) {
    write("binary.txt", &[0xff, 0xfe, 0xfd]);
    fails(
        ft_params(dir, "base.gguf", "binary.txt", "out.flck"),
        "cannot read corpus",
    );
    write("blank.txt", b"  \n ");
    fails(
        ft_params(dir, "base.gguf", "blank.txt", "out.flck"),
        "is empty",
    );
    write("short.txt", b"hi");
    fails(
        ft_params(dir, "base.gguf", "short.txt", "out.flck"),
        "supply more text",
    );
    fails(
        ft_params(dir, "base.gguf", "corpus.txt", "no_such_dir/out.flck"),
        "cannot write",
    );
}
