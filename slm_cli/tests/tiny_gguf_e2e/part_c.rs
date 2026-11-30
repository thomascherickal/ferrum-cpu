use super::*;

// The RAM guard reads /proc/meminfo, so it is inactive off Linux (Status 7.0.13).
#[cfg(target_os = "linux")]
#[test]
fn every_loading_command_refuses_a_model_over_the_ram_budget() {
    let t = Tmp::new("budget");
    if !write_over_budget_llama(&t.s("big.gguf")) {
        eprintln!("SKIPPED: the temp filesystem cannot create a 73 GB sparse file");
        return;
    }
    std::fs::write(t.s("c.txt"), "abc abc abc abc abc abc abc abc").unwrap();
    let (big, corpus) = (t.s("big.gguf"), t.s("c.txt"));
    let (out, ck) = (t.s("out.gguf"), t.s("out.flck"));
    for (args, what) in [
        (vec!["eval-gguf", &big, &corpus], "resident memory"),
        (vec!["run-gguf", &big, "abc"], "resident memory"),
        (vec!["export-gguf", &big, &out], "peak memory"),
        (vec!["finetune-gguf", &big, &corpus, &ck], "memory"),
    ] {
        let o = tt(&args);
        let text = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{args:?}: {text}");
        assert!(text.contains(what), "{args:?}: {text}");
        assert!(!std::path::Path::new(&out).exists() && !std::path::Path::new(&ck).exists());
    }
}

#[test]
fn eval_gguf_usage_options_and_short_text_are_refused() {
    let t = Tmp::new("evalerr");
    std::fs::write(t.s("m.gguf"), tiny_llama_gguf_with_tokens(&letter_vocab())).unwrap();
    std::fs::write(t.s("one.txt"), "a").unwrap();
    let (m, one) = (t.s("m.gguf"), t.s("one.txt"));
    for (args, want) in [
        (vec!["eval-gguf", &m], "usage: train_transformer eval-gguf"),
        (
            vec!["eval-gguf", &m, &one, "--quant", "fp8"],
            "--quant must be f32|int8|int4 (got 'fp8')",
        ),
        (vec!["eval-gguf", &m, &one], "at least two tokens"),
    ] {
        let o = tt(&args);
        let text = String::from_utf8_lossy(&o.stderr);
        assert!(
            !o.status.success() && text.contains(want),
            "{args:?}: {text}"
        );
    }
}

#[test]
fn eval_gguf_with_checkpoint_and_precision() {
    let t = Tmp::new("evalckpt");
    std::fs::write(t.s("m.gguf"), tiny_llama_gguf_with_tokens(&letter_vocab())).unwrap();
    std::fs::write(t.s("c.txt"), "abc abc abc abc abc abc abc abc").unwrap();
    let (m, c, ck) = (t.s("m.gguf"), t.s("c.txt"), t.s("o.flck"));
    ok(&[
        "finetune-gguf",
        &m,
        &c,
        &ck,
        "--epochs",
        "2",
        "--batch",
        "2",
        "--seq",
        "8",
        "--lr",
        "1e-2",
        "--threads",
        "1",
    ]);
    let base = ok(&["eval-gguf", &m, &c, "--quant", "int8"]);
    assert!(base.contains("Perplexity"), "{base}");
    // A checkpoint holds f32 weights: --quant is ignored with a note, and the scores change.
    let tuned = ok(&["eval-gguf", &m, &c, "--quant", "int8", "--resume", &ck]);
    assert!(tuned.contains("ignoring --quant int8"), "{tuned}");
    assert!(tuned.contains("applied fine-tuned checkpoint"), "{tuned}");
    let line = |s: &str| {
        s.lines()
            .find(|l| l.starts_with("Perplexity"))
            .unwrap()
            .to_string()
    };
    assert_ne!(line(&base), line(&tuned));
}

#[test]
fn info_describes_an_unrunnable_architecture_without_a_tokenizer() {
    let t = Tmp::new("infomamba");
    std::fs::write(t.s("m.gguf"), bare_gguf("mamba", 0)).unwrap();
    let text = ok(&["info", &t.s("m.gguf")]);
    assert!(text.contains("Tokenizer : none in file"), "{text}");
    assert!(
        text.contains("architecture 'mamba' is not runnable (llama / qwen2 only)"),
        "{text}"
    );
}
