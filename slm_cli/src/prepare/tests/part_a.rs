use super::*;

#[test]
fn rejected_summary_lists_nonzero_reasons_in_key_order() {
    assert!(write_manifest(Path::new("/nonexistent_dir_12345/m.json"), "").is_err());
    let mut r: BTreeMap<String, u64> = BTreeMap::new();
    r.insert("duplicate".into(), 0);
    r.insert("empty".into(), 0);
    assert_eq!(rejected_summary(&r), "none");
    r.insert("duplicate".into(), 3);
    r.insert("too_short".into(), 1);
    assert_eq!(rejected_summary(&r), "duplicate=3 too_short=1");
    assert_eq!(rejected_summary(&BTreeMap::new()), "none");
}

#[test]
fn every_rejection_reason_is_counted_in_the_manifest() {
    let d = tmpdir("reasons");
    let sep = "<|endoftext|>";
    let mut data = b"bad \xff bytes here".to_vec();
    for doc in [
        "   ",           // empty
        "tiny",          // too_short
        &"x".repeat(60), // too_long
        "a perfectly fine doc",
        "a perfectly fine doc", // duplicate
    ] {
        data.extend_from_slice(sep.as_bytes());
        data.extend_from_slice(doc.as_bytes());
    }
    std::fs::write(d.join("in.txt"), &data).unwrap();
    let mk = |lossy| PrepareOptions {
        lossy,
        min_chars: 5,
        max_chars: 40,
        dedup: true,
        ..opts(
            vec![d.join("in.txt").to_string_lossy().into()],
            &d.join("out"),
        )
    };
    // Invalid UTF-8 without --lossy is a clean error naming the flag.
    let e = run(&mk(false)).unwrap_err();
    assert!(e.contains("--lossy"), "{e}");
    let rep = run(&mk(true)).unwrap();
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("out/manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        m, rep.manifest,
        "the report carries the manifest as written"
    );
    let r = &m["rejected"];
    assert_eq!(r["invalid_utf8"], 0);
    assert_eq!(m["lossy_repaired"], 1);
    assert_eq!(r["empty"], 1);
    assert_eq!(r["too_short"], 1);
    assert_eq!(r["too_long"], 1);
    assert_eq!(r["duplicate"], 1);
    // The lossy doc (replacement char) and one "fine" doc are kept: 2 train docs.
    assert_eq!(m["outputs"]["train"]["documents"], 2);
    assert_eq!(rep.documents, [2, 0, 0]);
    assert_eq!(rep.lossy_repaired, 1);
    assert_eq!(rep.rejected["empty"], 1);
    assert_eq!(rep.manifest_path, d.join("out/manifest.json"));
    assert!(rep.summary(&mk(true)).ends_with(
        "(train=2 val=0 test=0)  rejected duplicate=1 empty=1 too_long=1 too_short=1  lossy_repaired=1"
    ));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn lossy_repaired_counts_only_kept_documents() {
    let d = tmpdir("lossy_kept");
    let data = b"ok\xff<|endoftext|>a valid kept document<|endoftext|>dup \xff doc<|endoftext|>dup \xff doc";
    std::fs::write(d.join("in.txt"), data).unwrap();
    let o = PrepareOptions {
        lossy: true,
        min_chars: 5,
        dedup: true,
        ..opts(
            vec![d.join("in.txt").to_string_lossy().into()],
            &d.join("out"),
        )
    };
    let rep = run(&o).unwrap();
    // "ok\xff" is too_short, second "dup \xff doc" is duplicate -> only 1 repaired doc kept.
    assert_eq!(rep.lossy_repaired, 1);
    assert_eq!(rep.rejected["too_short"], 1);
    assert_eq!(rep.rejected["duplicate"], 1);
    let _ = std::fs::remove_dir_all(&d);
}
