use super::*;

#[test]
fn eval_writes_json_metrics() {
    let d = tmp("evaljson");
    let corpus = d.join("c.txt");
    std::fs::write(&corpus, "the cat sat on the mat. ".repeat(60)).unwrap();
    let model = d.join("m.gguf");
    let st = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args([
            "train",
            corpus.to_str().unwrap(),
            model.to_str().unwrap(),
            "--context",
            "8",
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
            "270",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let json = d.join("m.json");
    let st = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args([
            "eval",
            model.to_str().unwrap(),
            corpus.to_str().unwrap(),
            "--json",
            json.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let v: serde_json::Value = serde_json::from_str(&read(&json)).unwrap();
    for k in [
        "perplexity",
        "cross_entropy_nats",
        "bits_per_token",
        "bits_per_byte",
        "tokens",
        "bytes",
        "seconds",
    ] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    let bpb = v["bits_per_byte"].as_f64().unwrap();
    let want = v["cross_entropy_nats"].as_f64().unwrap() * v["tokens"].as_f64().unwrap()
        / std::f64::consts::LN_2
        / v["bytes"].as_f64().unwrap();
    assert!((bpb - want).abs() < 1e-6);
}

#[test]
fn separator_at_eof_and_start_and_many_per_line() {
    let (ok, log, d, m) = prep_sep("sep_eof", b"alpha|beta|", "|", &[]);
    assert!(ok, "{log}");
    assert_eq!(d, strs(&["alpha", "beta"]));
    assert_eq!(m["rejected"]["empty"], 1, "trailing empty doc rejected");
    let (ok, _, d, _) = prep_sep("sep_many", b"a1|b2||c3|d4\ne5|f6\n", "|", &[]);
    assert!(ok);
    assert_eq!(d, strs(&["a1", "b2", "c3", "d4\ne5", "f6"]));
    let (_, _, d, m) = prep_sep("sep_start", b"|x1|y2", "|", &[]);
    assert_eq!(d, strs(&["x1", "y2"]));
    assert_eq!(m["rejected"]["empty"], 1);
}

#[test]
fn multi_line_separator_split_across_reads() {
    let (ok, log, d, _) = prep_sep("sep_ml", b"one a\ntwo\n\nthree\n\n\nfour\n\n", "\n\n", &[]);
    assert!(ok, "{log}");
    assert_eq!(d, strs(&["one a\ntwo", "three", "four"]));
    let (_, _, d, _) = prep_sep("sep_ml2", b"aa\nbb\n--\n--\ncc", "\n--\n--\n", &[]);
    assert_eq!(d, strs(&["aa\nbb", "cc"]));
}

#[test]
fn empty_separator_is_one_document() {
    let (ok, log, d, m) = prep_sep("sep_empty", b"line one\nline two|x\n", "", &[]);
    assert!(ok, "{log}");
    assert_eq!(d.len(), 1);
    assert!(d[0].contains("line one") && d[0].contains("line two|x"));
    assert_eq!(m["outputs"]["train"]["documents"], 1);
}
