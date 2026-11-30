use super::*;

#[test]
fn each_kind_accepts_valid_values() {
    let a = Args::parse(
        &s(&[
            "--n",
            "5",
            "--seed",
            "18446744073709551615",
            "--temp",
            "0.5",
            "--budget",
            "5e7",
            "--name",
            "-weird",
            "--stop",
            "",
        ]),
        SPEC,
    )
    .unwrap();
    assert_eq!(a.get("n", 0usize), 5);
    assert_eq!(a.get("seed", 0u64), u64::MAX);
    assert_eq!(a.get("temp", 0.0f32), 0.5);
    assert_eq!(a.get("budget", 0.0f64), 5e7);
    assert_eq!(a.value("name"), Some("-weird"));
    assert_eq!(a.get_all("stop"), vec![""]);
}

#[test]
fn get_falls_back_when_type_mismatches() {
    // A Str flag read as a number falls back to the default.
    let a = Args::parse(&s(&["--name", "abc"]), SPEC).unwrap();
    assert_eq!(a.get("name", 4usize), 4);
}

#[test]
fn kind_names() {
    assert_eq!(kind_name(Kind::Usize), "a non-negative integer");
    assert_eq!(kind_name(Kind::U64), "a non-negative integer");
    assert_eq!(kind_name(Kind::F32), "a number");
    assert_eq!(kind_name(Kind::F64), "a number");
    assert_eq!(kind_name(Kind::Str), "a string");
    assert_eq!(kind_name(Kind::StrList), "a string");
    assert_eq!(kind_name(Kind::Bool), "a string");
}

#[test]
fn prepare_accepts_repeated_input_and_every_documented_flag() {
    let a = Args::parse_for(
        "prepare",
        &s(&[
            "--input",
            "a.txt",
            "--input",
            "dir",
            "--out",
            "o",
            "--doc-sep",
            "<|endoftext|>",
            "--lossy",
            "--nfkc",
            "--lowercase",
            "--strip-gutenberg",
            "--dedup",
            "--min-chars",
            "10",
            "--max-chars",
            "500",
            "--val-frac",
            "0.1",
            "--test-frac",
            "0.2",
            "--seed",
            "7",
        ]),
        PREPARE_FLAGS,
    )
    .unwrap();
    assert_eq!(a.get_all("input"), vec!["a.txt", "dir"]);
    assert_eq!(a.value("out"), Some("o"));
    assert!(a.has("lossy") && a.has("nfkc") && a.has("dedup"));
    assert_eq!(a.get("val-frac", 0.0f64), 0.1);
    assert_eq!(a.get("seed", 0u64), 7);
}
