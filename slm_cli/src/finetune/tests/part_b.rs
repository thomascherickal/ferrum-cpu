use super::*;

/// One epoch on the stub model writes a checkpoint that a resumed run and `run-gguf` accept.
#[test]
fn writes_a_checkpoint_that_resumes_and_runs() {
    let t = Tmp::new("finetune_ok");
    let model = t.write("m.gguf", tiny_llama_gguf(Some(&letter_vocab()), &[]));
    let corpus = t.write("c.txt", "abc abc abc abc abc abc");
    let out = t.path("o.flck");
    let common = ["--batch", "2", "--seq", "6", "--threads", "1"];
    let mut raw = vec![
        model.as_str(),
        corpus.as_str(),
        out.as_str(),
        "--epochs",
        "1",
    ];
    raw.extend_from_slice(&common);
    finetune(&raw).unwrap();
    let first = std::fs::read(&out).unwrap();
    assert!(!first.is_empty());
    let out2 = t.path("o2.flck");
    let mut raw = vec![
        model.as_str(),
        corpus.as_str(),
        out2.as_str(),
        "--epochs",
        "2",
    ];
    raw.extend_from_slice(&common);
    raw.extend_from_slice(&["--resume", &out, "--warmup", "2"]);
    finetune(&raw).unwrap();
    assert_ne!(
        std::fs::read(&out2).unwrap(),
        first,
        "the resumed run trained further"
    );
    crate::run_gguf::cmd_run_gguf(&args(
        "run-gguf",
        &[
            &model, "abc", "--resume", &out2, "--max", "2", "--temp", "0", "--quant", "int8",
        ],
    ))
    .unwrap();
    crate::eval_gguf::cmd_eval_gguf(&args(
        "eval-gguf",
        &[
            &model, &corpus, "--resume", &out2, "--quant", "int8", "--ctx", "6",
        ],
    ))
    .unwrap();
    crate::export::cmd_export_gguf(&args(
        "export-gguf",
        &[
            &model,
            &t.path("exp.gguf"),
            "--resume",
            &out2,
            "--quant",
            "f32",
        ],
    ))
    .unwrap();

    // RAM refusal
    let e = crate::memory::with_available_memory_override(10, || err(finetune(&raw)));
    assert!(e.contains("training memory"));

    // No tokenizer refusal
    let no_tok = t.write("no_tok.gguf", tiny_llama_gguf(None, &[]));
    let e = err(finetune(&[
        &no_tok,
        &corpus,
        &out,
        "--epochs",
        "1",
        "--batch",
        "2",
        "--seq",
        "6",
        "--threads",
        "1",
    ]));
    assert!(e.contains("this GGUF has no tokenizer"), "{e}");

    // Thread capping note
    let mut raw_threads = raw.clone();
    raw_threads.retain(|&s| s != "--threads" && s != "1");
    raw_threads.extend_from_slice(&["--threads", "16", "--force"]);
    crate::memory::with_available_memory_override(100_000, || finetune(&raw_threads).unwrap());
}
