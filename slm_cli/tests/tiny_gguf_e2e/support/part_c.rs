use super::*;

/// eval-gguf on base, base plus checkpoint and the exported file (see `round_trip`).
pub(in super::super) fn eval_matches(t: &Tmp, base: &str, corpus: &str, ck: &str, tuned: &str) {
    // eval-gguf: the fine-tune lowers the loss on its own training text, and scoring base plus
    // checkpoint equals scoring the exported file.
    let eval = |model: &str, extra: &[&str]| -> serde_json::Value {
        let json = t.s("eval.json");
        let mut a = vec!["eval-gguf", model, corpus, "--json", &json];
        a.extend(extra);
        let out = ok(&a);
        for key in [
            "Predictions",
            "Cross-entropy",
            "Bits/token",
            "Perplexity",
            "Bits/byte",
        ] {
            assert!(out.contains(key), "missing {key}: {out}");
        }
        serde_json::from_slice(&std::fs::read(json).unwrap()).unwrap()
    };
    let (before, after, via_export) = (
        eval(base, &[]),
        eval(base, &["--resume", ck]),
        eval(tuned, &[]),
    );
    let nats = |j: &serde_json::Value| j["cross_entropy_nats"].as_f64().unwrap();
    assert!(nats(&before).is_finite() && nats(&before) > 0.0);
    assert!(
        nats(&after) < nats(&before),
        "{} !< {}",
        nats(&after),
        nats(&before)
    );
    assert_eq!(after["tokens"], before["tokens"]);
    assert!((nats(&after) - nats(&via_export)).abs() < 1e-4);
    let (w, bad) = (
        eval(base, &["--ctx", "8"]),
        tt(&["eval-gguf", base, corpus, "--ctx", "99"]),
    );
    assert!(w["tokens"].as_u64().unwrap() > 0);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--ctx must be between 2 and 16"));
}

/// The exported file re-opens as a llama GGUF shaped like the base, and `info` describes it
/// (and the checkpoint) correctly.
pub(in super::super) fn exported_file_is_described(base: &str, tuned: &str, ck: &str) {
    // The exported file is a loadable llama GGUF with the same shape as the base.
    let (b, e) = (Gguf::open(base).unwrap(), Gguf::open(tuned).unwrap());
    assert_eq!(e.architecture(), Some("llama"));
    assert_eq!(e.tensors.len(), b.tensors.len());
    e.load_llama_prec(None).unwrap();
    // `info` describes an imported llama file from its header.
    let info = ok(&["info", tuned]);
    let params: usize = e.tensors.iter().map(|t| t.num_elements()).sum();
    for want in [
        "Format    : GGUF v3 (llama, f32)".to_string(),
        format!("Params    : {params}"),
        "Layers    : 2".to_string(),
        "Dim       : 8".to_string(),
        "Heads     : 2 (2 KV)".to_string(),
        "Vocab     : 32".to_string(),
        "Context   : 16".to_string(),
    ] {
        assert!(info.contains(&want), "missing {want:?}: {info}");
    }
    assert!(info.contains("Tokenizer : "), "{info}");
    // A fine-tune checkpoint is not a model: say what it is instead of a format error.
    let i = ok(&["info", ck]);
    assert!(i.contains("ferrum-llama-checkpoint"), "{i}");
}

/// The `finetune-gguf` runner of the mid-epoch resume test: (corpus, out, threads, extra flags).
pub(in super::super) type Ft<'a> = dyn Fn(&str, &str, &str, &[&str]) -> Output + 'a;
