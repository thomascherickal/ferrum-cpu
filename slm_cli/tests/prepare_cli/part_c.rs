use super::*;

#[test]
fn invalid_utf8_errors_unless_lossy() {
    let d = tmp("utf8");
    let input = d.join("raw.bin");
    std::fs::write(&input, b"good text\n<|endoftext|>\nbad \xff\xfe bytes").unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(
        log.contains("invalid UTF-8") && log.contains("byte"),
        "{log}"
    );
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--lossy",
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ]);
    assert!(ok, "{log}");
    assert!(read(&out.join("train.txt")).contains("bad \u{FFFD}"));
}

#[test]
fn length_filters_and_directory_input() {
    let d = tmp("dir");
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    std::fs::write(inp.join("b.txt"), "tiny").unwrap();
    std::fs::write(inp.join("a.txt"), "a long enough document here").unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        inp.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--min-chars",
        "10",
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ]);
    assert!(ok, "{log}");
    assert_eq!(
        docs(&out.join("train.txt")),
        vec!["a long enough document here".to_string()]
    );
    let m: serde_json::Value = serde_json::from_str(&read(&out.join("manifest.json"))).unwrap();
    assert_eq!(m["rejected"]["too_short"], 1);
    assert!(
        m["inputs"][0]["path"].as_str().unwrap().ends_with("a.txt"),
        "inputs sorted"
    );
}
