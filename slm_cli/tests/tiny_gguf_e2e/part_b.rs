use super::*;

#[test]
fn untied_llama_finetune_export_run_round_trip() {
    round_trip("untied", tiny_llama_gguf_with_tokens(&letter_vocab()));
}

#[test]
fn tied_embedding_llama_finetune_export_run_round_trip() {
    round_trip("tied", common::tiny_llama_gguf_tied(&letter_vocab()));
}

#[test]
fn runtime_exports_refuse_llama_and_write_a_modelfile_for_gpt2() {
    let t = Tmp::new("ollama");
    std::fs::write(
        t.s("llama.gguf"),
        tiny_llama_gguf_with_tokens(&letter_vocab()),
    )
    .unwrap();
    let mf = t.s("llama.Modelfile");
    for args in [
        vec![
            "export-ollama",
            &t.s("llama.gguf"),
            "x",
            "--modelfile-only",
            &mf,
        ],
        vec!["export-lmstudio", &t.s("llama.gguf")],
    ] {
        let o = tt(&args);
        let text = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{args:?}");
        assert!(
            text.contains("architecture 'llama': Ferrum exports only its own gpt2 models")
                && text.contains("Modelfile by hand (Manual 9.5)"),
            "{text}"
        );
    }
    assert!(!std::path::Path::new(&mf).exists());

    // A trained BPE model is a gpt2 GGUF: --modelfile-only writes the Modelfile and runs nothing.
    std::fs::write(t.s("c.txt"), "the cat sat on the mat. ".repeat(30)).unwrap();
    ok(&[
        "train",
        &t.s("c.txt"),
        &t.s("m.gguf"),
        "--context",
        "16",
        "--embed",
        "16",
        "--heads",
        "2",
        "--blocks",
        "1",
        "--hidden",
        "32",
        "--epochs",
        "1",
        "--vocab",
        "280",
        "--threads",
        "1",
    ]);
    let model = t.s("m.gguf");
    let out = t.s("m.Modelfile");
    // An empty PATH and a fake HOME make sure no real Ollama could be found even by accident.
    let o = Command::new(BIN)
        .args(["export-ollama", &model, "tiny", "--modelfile-only", &out])
        .env("PATH", "")
        .env("HOME", &t.0)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains(&format!("FROM \"{model}\"")), "{text}");
    assert!(text.contains("TEMPLATE \"{{ .Prompt }}\""), "{text}");
    assert!(text.contains("PARAMETER stop \"<|endoftext|>\""), "{text}");
    assert!(text.contains("PARAMETER num_ctx 16"), "{text}");
}
