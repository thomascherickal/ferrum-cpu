use super::*;

/// Regression: the summary printed the rejection map with `{:?}` (`Object {"duplicate": Number(1)..`).
#[test]
fn summary_line_lists_only_nonzero_rejections_readably() {
    let d = tmp("summary");
    let input = d.join("raw.txt");
    std::fs::write(
        &input,
        "Same story here, long enough.<|endoftext|>Same story here, long enough.<|endoftext|>hi",
    )
    .unwrap();
    let o1 = d.join("o");
    let args = [
        "--input",
        input.to_str().unwrap(),
        "--out",
        o1.to_str().unwrap(),
        "--min-chars",
        "10",
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ];
    let (ok, log) = prepare(&[&args[..], &["--dedup"]].concat());
    assert!(ok, "{log}");
    assert!(
        log.contains("rejected duplicate=1 too_short=1"),
        "unexpected summary: {log}"
    );
    assert!(!log.contains("Object") && !log.contains("Number"), "{log}");
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        d.join("o2").to_str().unwrap(),
        "--min-chars",
        "1",
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ]);
    assert!(ok && log.trim_end().ends_with("rejected none"), "{log}");
}

#[test]
fn empty_and_whitespace_only_inputs_produce_consistent_empty_outputs() {
    // Nothing survives cleaning: the empty-train error (D4), nothing written.
    for (name, raw) in [("empty", ""), ("blank", "  \n\n\t \r\n<|endoftext|>\n  ")] {
        let (ok, log, d, m) = prep_sep(name, raw.as_bytes(), "<|endoftext|>", &[]);
        assert!(
            !ok && log.contains("train split is empty: 0 documents found"),
            "{name}: {log}"
        );
        assert!(d.is_empty() && m.is_null(), "{name}: nothing is written");
    }
}

#[test]
fn huge_single_line_is_rejected_as_too_long_not_buffered_twice() {
    // 3 MiB, no newline, spans several read chunks; one small document keeps train non-empty.
    let raw = format!("{}<|endoftext|>small", "x".repeat(3 << 20));
    let (ok, log, d, m) = prep_sep(
        "huge",
        raw.as_bytes(),
        "<|endoftext|>",
        &["--max-chars", "1000"],
    );
    assert!(ok, "{log}");
    assert_eq!(d, strs(&["small"]));
    assert_eq!(m["rejected"]["too_long"], 1);
    assert_eq!(m["inputs"][0]["bytes"], raw.len() as u64);
    assert_eq!(m["inputs"][0]["sha256"], sha_hex(raw.as_bytes()));
}

/// Regression: a lone `\r` (classic Mac line ending) was deleted, gluing the words around it.
#[test]
fn lone_carriage_returns_separate_words_like_crlf_does() {
    let raw = "first line.\rsecond line.\r\nthird line.\n\rfourth";
    let (ok, log, d, _) = prep_sep("cr", raw.as_bytes(), "<|endoftext|>", &[]);
    assert!(ok, "{log}");
    assert_eq!(d.len(), 1);
    let words: Vec<&str> = d[0].split_whitespace().collect();
    assert_eq!(
        words,
        ["first", "line.", "second", "line.", "third", "line.", "fourth"],
        "{:?}",
        d[0]
    );
}

#[test]
fn bom_nul_and_control_bytes_are_stripped_everywhere() {
    let raw = "\u{FEFF}Once\u{0}upon\u{1b}[0m a time.<|endoftext|>\u{FEFF}\u{FEFF}Second\u{200D} tale ok.";
    let (ok, log, d, _) = prep_sep("ctl", raw.as_bytes(), "<|endoftext|>", &[]);
    assert!(ok, "{log}");
    assert_eq!(d, strs(&["Onceupon[0m a time.", "Second tale ok."]));
}
