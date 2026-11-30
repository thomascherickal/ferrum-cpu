use super::*;

/// Regression: `--out` inside `--input` re-ingested the previous run's splits and manifest.
#[test]
fn out_inside_input_dir_is_not_reingested_and_rerun_is_idempotent() {
    let d = tmp("out_in_in");
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    std::fs::write(inp.join("a.txt"), stories(30)).unwrap();
    std::fs::write(
        inp.join("b.txt"),
        "Another tale about a blue kite and a dog.",
    )
    .unwrap();
    let out = inp.join("out");
    let run = || {
        prepare(&[
            "--input",
            inp.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--min-chars",
            "10",
        ])
    };
    let (ok, log) = run();
    assert!(ok, "{log}");
    let first: Vec<String> = ["train", "val", "test"]
        .iter()
        .map(|s| read(&out.join(format!("{s}.txt"))))
        .collect();
    let m1 = manifest(&out);
    let (ok, log) = run();
    assert!(ok, "{log}");
    let second: Vec<String> = ["train", "val", "test"]
        .iter()
        .map(|s| read(&out.join(format!("{s}.txt"))))
        .collect();
    assert_eq!(first, second, "second run must reproduce the first");
    let m2 = manifest(&out);
    assert_eq!(m1, m2);
    let paths: Vec<&str> = m2["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths.len(), 2, "outputs leaked into the inputs: {paths:?}");
    assert!(paths.iter().all(|p| !p.contains("/out/")), "{paths:?}");
}

/// Regression: naming a file inside `--out` as input truncated it before reading it.
#[test]
fn input_file_inside_out_is_refused_and_left_untouched() {
    let d = tmp("in_in_out");
    let out = d.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let f = out.join("train.txt");
    std::fs::write(&f, stories(10)).unwrap();
    let (ok, log) = prepare(&[
        "--input",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(!ok && log.contains("inside --out"), "{log}");
    assert_eq!(
        read(&f),
        stories(10),
        "the named file must not be truncated"
    );
}
