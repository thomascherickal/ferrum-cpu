use super::*;

#[test]
fn every_subcommand_prints_its_usage_when_arguments_are_missing() {
    for (args, usage) in [
        (&["train", "c.txt"][..], "usage: train_transformer train "),
        (&["run", "c.txt", "m.gguf"], "usage: train_transformer run "),
        (
            &["generate", "m.gguf"],
            "usage: train_transformer generate ",
        ),
        (&["eval", "m.gguf"], "usage: train_transformer eval "),
        (&["info"], "usage: train_transformer info"),
        (&["run-gguf"], "usage: train_transformer run-gguf "),
        (
            &["finetune-gguf", "m.gguf", "c.txt"],
            "usage: train_transformer finetune-gguf ",
        ),
        (
            &["export-gguf", "in.gguf"],
            "usage: train_transformer export-gguf ",
        ),
    ] {
        let (ok, out) = tt(args);
        assert!(!ok && out.contains(usage), "{args:?}: {out}");
    }
}

/// `train` twice: the second call finds the model and skips training; `--sample` prints one;
/// `run` trains when the model is missing and reuses it after.
#[test]
fn train_skips_existing_models_samples_and_run_trains_when_missing() {
    let d = tmp("train");
    let corpus = d.join("c.txt");
    std::fs::write(&corpus, "the cat sat on the mat. ".repeat(30)).unwrap();
    let model = d.join("m.gguf");
    let small = [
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
        "0",
    ];
    let args = |extra: &[&'static str]| -> Vec<String> {
        let mut v: Vec<String> = ["train", s(&corpus), s(&model)]
            .iter()
            .map(|x| x.to_string())
            .collect();
        v.extend(small.iter().chain(extra).map(|x| x.to_string()));
        v
    };
    let run = |v: Vec<String>| {
        let r: Vec<&str> = v.iter().map(String::as_str).collect();
        tt(&r)
    };
    let (ok, out) = run(args(&["--sample"]));
    assert!(ok, "{out}");
    assert!(out.contains("── sample ──"), "{out}");
    let (ok, out) = run(args(&["--sample"]));
    assert!(ok, "{out}");
    assert!(
        out.contains("already exists") && out.contains("Skipping training"),
        "{out}"
    );
    assert!(
        out.contains("── sample ──"),
        "sample also after a load: {out}"
    );

    // `run` with no model file trains first, then generates; the next call reuses it.
    let model2 = d.join("m2.gguf");
    let mut r = vec!["run", s(&corpus), s(&model2), "the", "cat"];
    r.extend(small);
    r.extend(["--chars", "10"]);
    let (ok, out) = tt(&r);
    assert!(ok, "{out}");
    assert!(model2.exists() && !out.contains("no retraining"), "{out}");
    let (ok, out) = tt(&r);
    assert!(ok && out.contains("no retraining needed"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}
