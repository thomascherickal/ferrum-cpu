use super::*;

/// Manifest invariants on a messy run: hashes/sizes match the real files, and
/// documents + rejections account for every raw document.
#[test]
fn manifest_hashes_sizes_and_counts_match_the_files() {
    let d = tmp("mani");
    let input = d.join("raw.txt");
    let mut raw = stories(200);
    raw.push_str("<|endoftext|>x<|endoftext|><|endoftext|>"); // too_short, empty
    raw.push_str("Story number 3. Tom had a red ball."); // duplicate
    std::fs::write(&input, &raw).unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--dedup",
        "--min-chars",
        "10",
        "--doc-sep",
        "<|endoftext|>",
    ]);
    assert!(ok, "{log}");
    let m = manifest(&out);
    let mut kept = 0u64;
    for s in ["train", "val", "test"] {
        let bytes = std::fs::read(out.join(format!("{s}.txt"))).unwrap();
        let o = &m["outputs"][s];
        assert_eq!(o["bytes"], bytes.len() as u64, "{s}");
        assert_eq!(o["sha256"], sha_hex(&bytes), "{s}");
        kept += o["documents"].as_u64().unwrap();
    }
    assert_eq!(m["inputs"][0]["sha256"], sha_hex(raw.as_bytes()));
    assert_eq!(m["inputs"][0]["bytes"], raw.len() as u64);
    let rejected: u64 = m["rejected"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    let raw_docs = raw.split("<|endoftext|>").count() as u64;
    assert_eq!(kept + rejected, raw_docs);
    assert_eq!(m["rejected"]["duplicate"], 1);
    assert_eq!(m["rejected"]["too_short"], 1);
    assert_eq!(m["rejected"]["empty"], 1);
}
