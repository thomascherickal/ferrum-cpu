use super::*;

#[test]
fn omitted_fields_take_the_cli_defaults() {
    let p = params(json!({}));
    assert_eq!(p.quant, "int8", "absent quant saves int8, like --quant");
    assert!(p.qat, "QAT is on unless the form turns it off");
    assert_eq!(
        (p.window_stride, p.max_tokens, p.checkpoint_every),
        (0, 0, 0)
    );
    assert!(p.tokenizer_path.is_empty() && p.checkpoint_path.is_empty());
    assert!(!p.resume && !p.force && p.val_fraction == 0.0);
    let p = params(json!({"qat": false, "quant": "f32"}));
    assert!(!p.qat && p.quant == "f32");
}

#[test]
fn max_seconds_and_metrics_csv_default_off() {
    let p = params(json!({}));
    assert_eq!((p.max_seconds, p.metrics_csv.as_str()), (None, ""));
    let p = params(json!({"maxSeconds": 1.5, "metricsCsv": "m.csv"}));
    assert_eq!(
        (p.max_seconds, p.metrics_csv.as_str()),
        (Some(1.5), "m.csv")
    );
}

#[test]
fn metrics_csv_is_checked_like_the_cli() {
    let dir = tmp("train_metrics_check");
    let s = |n: &str| dir.join(n).to_string_lossy().into_owned();
    let with = |csv: String, extra: Value| {
        let mut e = json!({"metricsCsv": csv, "modelPath": s("m.gguf"), "corpusPath": s("c.txt")});
        for (k, v) in extra.as_object().unwrap() {
            e[k] = v.clone();
        }
        check_metrics_csv(&params(e))
    };
    assert_eq!(
        with(String::new(), json!({})),
        Ok(()),
        "off needs no checks"
    );
    assert_eq!(with(s("sub/log.csv"), json!({})), Ok(()));
    let e = with(s("m.gguf"), json!({})).unwrap_err();
    assert!(
        e.contains("the model output and --metrics-csv are the same file"),
        "{e}"
    );
    let e = with(s("k"), json!({"checkpointPath": s("k")})).unwrap_err();
    assert!(e.contains("--checkpoint and --metrics-csv"), "{e}");
    let e = with(s("k"), json!({"checkpointPath": s("k"), "resume": true})).unwrap_err();
    assert!(e.contains("--resume and --metrics-csv"), "{e}");
    let e = with(dir.to_string_lossy().into_owned(), json!({})).unwrap_err();
    assert!(e.contains("is a directory"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

/// Non-default values reach the engine: the CSV is written, and a tiny budget stops the run.
#[test]
fn metrics_csv_and_max_seconds_reach_the_training_config() {
    let (_app, w) = app();
    let dir = tmp("train_budget_csv");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abc abd abe ".repeat(8)).unwrap();
    let csv = dir.join("log.csv");
    let mut p = required();
    p["corpusPath"] = json!(corpus);
    p["modelPath"] = json!(dir.join("m.gguf"));
    p["metricsCsv"] = json!(csv);
    call(&w, "train_slm", json!({ "params": p.clone() })).unwrap();
    let log = std::fs::read_to_string(&csv).unwrap();
    assert!(log.starts_with("step,epoch,loss"), "{log}");
    assert!(log.lines().count() >= 2, "a row per step: {log}");
    p["epochs"] = json!(100000);
    p["maxSeconds"] = json!(0.05);
    let r = call(&w, "train_slm", json!({ "params": p.clone() })).unwrap();
    assert_eq!(r["stopped"], true, "the deadline ended the run");
    let mut bad = p;
    bad["maxSeconds"] = json!(0);
    let e = call(&w, "train_slm", json!({ "params": bad })).unwrap_err();
    assert!(msg(&e).starts_with("--max-seconds must be"), "{}", msg(&e));
    let _ = std::fs::remove_dir_all(dir);
}
