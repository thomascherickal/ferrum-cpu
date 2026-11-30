use super::*;

#[test]
fn invalid_utf8_error_reports_exact_byte_offset() {
    // doc 1 = "good text\n" (10) + sep (13); doc 2 starts at 23, "\nbad " = 5 valid bytes.
    let raw = b"good text\n<|endoftext|>\nbad \xff\xfe bytes";
    let (ok, log, _, _) = prep_sep("off1", raw, "<|endoftext|>", &[]);
    assert!(!ok);
    assert!(log.contains("invalid UTF-8 at byte 28"), "{log}");
    let (ok, log, _, _) = prep_sep("off0", b"ab\xffcd", "<|endoftext|>", &[]);
    assert!(!ok);
    assert!(log.contains("invalid UTF-8 at byte 2"), "{log}");
}

#[test]
fn lossy_counts_documents_needing_replacement() {
    let raw = b"fine doc\n<|endoftext|>\nbad \xff one\n<|endoftext|>\nbad \xfe two\n<|endoftext|>\nfine 2";
    let (ok, log, d, m) = prep_sep("lossy_cnt", raw, "<|endoftext|>", &["--lossy"]);
    assert!(ok, "{log}");
    assert_eq!(d.len(), 4);
    // Kept documents are repaired, not rejected: their own counter, in the manifest and summary.
    assert_eq!(m["rejected"]["invalid_utf8"], 0);
    assert_eq!(m["lossy_repaired"], 2);
    assert!(log.contains("lossy_repaired=2"), "{log}");
    assert!(log.contains("rejected none"), "{log}");
    // Nothing repaired: the key is absent, so such a manifest is unchanged from before.
    let (_, log, _, m) = prep_sep("lossy_none", b"all good", "<|endoftext|>", &["--lossy"]);
    assert_eq!(m["rejected"]["invalid_utf8"], 0);
    assert!(m.get("lossy_repaired").is_none(), "{m}");
    assert!(!log.contains("lossy_repaired"), "{log}");
}

/// D2: a failed run (bad input, missing input, bad UTF-8 after good files) keeps the previous
/// outputs byte-identical and leaves no `.part` files.
#[test]
fn failed_run_keeps_previous_outputs_byte_identical() {
    let d = tmp("keep");
    let good = d.join("good.txt");
    std::fs::write(&good, stories(50)).unwrap();
    let out = d.join("out");
    let (g, o) = (good.to_str().unwrap(), out.to_str().unwrap());
    let (ok, log) = prepare(&["--input", g, "--out", o]);
    assert!(ok, "{log}");
    let before = snapshot(&out);
    let mut expected: Vec<String> = NAMES.iter().map(|s| s.to_string()).collect();
    expected.sort();
    let bad = d.join("bad.txt");
    std::fs::write(&bad, b"fine text\n<|endoftext|>\noops \xff").unwrap();
    let b = bad.to_str().unwrap();
    let missing = d.join("nope");
    let m = missing.to_str().unwrap();
    for inputs in [vec![b], vec![g, b], vec![m], vec![g, m]] {
        let mut args = vec!["--out", o];
        for i in &inputs {
            args.extend(["--input", i]);
        }
        let (ok, log) = prepare(&args);
        assert!(!ok, "{inputs:?}: {log}");
        assert_eq!(snapshot(&out), before, "{inputs:?} changed the outputs");
        assert_eq!(dir_names(&out), expected, "{inputs:?} left stray files");
    }
    // An empty train split is also a failure that keeps them.
    let tiny = d.join("tiny.txt");
    std::fs::write(&tiny, "one single document").unwrap();
    let (ok, _) = prepare(&[
        "--input",
        tiny.to_str().unwrap(),
        "--out",
        o,
        "--val-frac",
        "0.9999",
        "--test-frac",
        "0",
    ]);
    assert!(!ok);
    assert_eq!(snapshot(&out), before);
}

/// D2: a failed run into a fresh `--out` leaves no files at all (no empty splits, no `.part`).
#[test]
fn failed_run_into_a_fresh_dir_leaves_no_files() {
    let d = tmp("fresh");
    let bad = d.join("bad.txt");
    std::fs::write(&bad, b"oops \xff").unwrap();
    let out = d.join("out");
    let (ok, _) = prepare(&[
        "--input",
        bad.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(dir_names(&out).is_empty(), "{:?}", dir_names(&out));
}
