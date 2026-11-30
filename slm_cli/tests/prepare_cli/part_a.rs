use super::*;

#[test]
fn prepare_writes_splits_and_manifest() {
    let d = tmp("basic");
    let input = d.join("raw.txt");
    std::fs::write(&input, stories(400)).unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "{log}");
    let n: usize = ["train", "val", "test"]
        .iter()
        .map(|s| docs(&out.join(format!("{s}.txt"))).len())
        .sum();
    assert_eq!(n, 400);
    let val = docs(&out.join("val.txt")).len();
    assert!((5..=40).contains(&val), "val docs {val}");
    let m: serde_json::Value = serde_json::from_str(&read(&out.join("manifest.json"))).unwrap();
    let train_bytes = std::fs::read(out.join("train.txt")).unwrap();
    use sha2::Digest;
    let hex = sha2::Sha256::digest(&train_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(m["outputs"]["train"]["sha256"], hex);
    assert_eq!(m["outputs"]["train"]["bytes"], train_bytes.len());
}

#[test]
fn prepare_is_deterministic() {
    let d = tmp("det");
    let input = d.join("raw.txt");
    std::fs::write(&input, stories(200)).unwrap();
    for o in ["a", "b"] {
        let (ok, log) = prepare(&[
            "--input",
            input.to_str().unwrap(),
            "--out",
            d.join(o).to_str().unwrap(),
            "--dedup",
            "--nfkc",
        ]);
        assert!(ok, "{log}");
    }
    for f in ["train.txt", "val.txt", "test.txt"] {
        assert_eq!(
            std::fs::read(d.join("a").join(f)).unwrap(),
            std::fs::read(d.join("b").join(f)).unwrap()
        );
    }
    // Manifests differ only in the --out argument.
    // The manifest is JSON, so Windows paths appear with doubled backslashes: replace both forms.
    let strip = |sub: &str| {
        let p = d.join(sub);
        let p = p.to_str().unwrap();
        read(&d.join(sub).join("manifest.json"))
            .replace(&p.replace('\\', "\\\\"), "OUT")
            .replace(p, "OUT")
    };
    let (ma, mb) = (strip("a"), strip("b"));
    assert_eq!(ma, mb);
}
