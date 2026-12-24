use super::*;

#[test]
fn arguments_are_checked_before_training() {
    assert!(err(train(&["c.txt"])).starts_with("usage: train_transformer train "));
    assert!(err(train(&[
        "c.txt",
        "m.gguf",
        "--resume",
        "/nonexistent/x.fckp"
    ]))
    .contains("does not exist"));
    let t = Tmp::new("train_args");
    let corpus = t.write("c.txt", "abc abc abc");
    let m = t.path("m.gguf");
    let bad = |extra: &[&str]| {
        let mut raw = vec![corpus.as_str(), m.as_str()];
        raw.extend_from_slice(extra);
        err(train(&raw))
    };
    assert_eq!(
        bad(&["--quant", "q4"]),
        "--quant must be int8|int4|f32 (got 'q4')"
    );
    assert!(bad(&["--lr", "0"]).contains("--lr"));
    assert!(bad(&["--dropout", "1.5"]).contains("--dropout"));
    assert!(bad(&["--tokens", "-5"]).contains("--tokens"));
    assert!(bad(&["--epochs", "0"]).contains("--epochs"));
    assert!(bad(&["--batch", "0"]).contains("--batch"));
    assert!(bad(&["--metrics-csv", &m]).contains("--metrics-csv"));
    // Below a regular file: uncreatable on every OS (see eval_gguf's test).
    let blocker = t.write("blocker", "x");
    let under_file = format!("{blocker}/dir/m.csv");
    assert!(bad(&["--metrics-csv", &under_file]).contains("blocker"));
    // (With the corpus as the model path, `cmd_train` would load the existing file instead.)
    let a = args("train", &[]);
    let e = err(train_and_save("abc abc", &corpus, &corpus, &a));
    assert!(
        e.contains("the model output") && e.contains("the corpus"),
        "{e}"
    );
    assert!(
        !std::path::Path::new(&m).exists(),
        "nothing written on an error"
    );
    assert!(err(train(&[&t.path("none.txt"), &m])).starts_with("cannot read corpus "));
    let ck1 = t.write("a.fckp", b"stub");
    let ck2 = t.path("b.fckp");
    let e = bad(&["--resume", &ck1, "--checkpoint", &ck2]);
    assert!(e.contains("--resume") && e.contains("--checkpoint"), "{e}");
}

#[test]
fn trains_saves_each_precision_and_skips_an_existing_model() {
    let t = Tmp::new("train_ok");
    let model = micro_model(&t, "m.gguf");
    let slm = GenerativeSLM::load(&model).unwrap();
    assert_eq!(slm.meta.input_dim, 8, "--context reached the model");
    let int8 = std::fs::read(&model).unwrap();
    let corpus = t.path("m.gguf.txt");
    // The model exists: train loads it and writes nothing.
    let mut raw = vec![corpus.as_str(), model.as_str()];
    raw.extend_from_slice(&MICRO);
    raw.push("--sample");
    train(&raw).unwrap();
    assert_eq!(std::fs::read(&model).unwrap(), int8);
    // --force retrains (here with another seed, so the weights differ).
    raw.extend_from_slice(&["--force", "--seed", "2"]);
    train(&raw).unwrap();
    assert_ne!(std::fs::read(&model).unwrap(), int8);
    for quant in ["f32", "int4"] {
        let mut r = raw.clone();
        r.extend_from_slice(&["--quant", quant]);
        train(&r).unwrap();
        assert_eq!(
            GenerativeSLM::load(&model).unwrap().meta.input_dim,
            8,
            "{quant}"
        );
    }
    print_sample(&slm, "abc abd").unwrap();
}
