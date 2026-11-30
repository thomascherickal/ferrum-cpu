use super::*;

pub(in super::super) fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_prep_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(in super::super) fn prepare(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .arg("prepare")
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).to_string() + &String::from_utf8_lossy(&out.stdout),
    )
}

pub(in super::super) fn stories(n: usize) -> String {
    (0..n)
        .map(|i| format!("Story number {i}. Tom had a red ball."))
        .collect::<Vec<_>>()
        .join("\n<|endoftext|>\n")
}

pub(in super::super) fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

pub(in super::super) fn docs(p: &Path) -> Vec<String> {
    let t = read(p);
    if t.is_empty() {
        return vec![];
    }
    t.split("\n<|endoftext|>\n").map(String::from).collect()
}

/// Run prepare on `raw` with `--doc-sep sep`, no val/test split, no length
/// floor; returns (ok, log, train docs, manifest).
pub(in super::super) fn prep_sep(
    name: &str,
    raw: &[u8],
    sep: &str,
    extra: &[&str],
) -> (bool, String, Vec<String>, serde_json::Value) {
    let d = tmp(name);
    let input = d.join("raw.txt");
    std::fs::write(&input, raw).unwrap();
    let out = d.join("out");
    let mut a = vec![
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--doc-sep",
        sep,
        "--val-frac",
        "0",
        "--test-frac",
        "0",
        "--min-chars",
        "1",
    ];
    a.extend_from_slice(extra);
    let (ok, log) = prepare(&a);
    let m = std::fs::read_to_string(out.join("manifest.json"))
        .map(|t| serde_json::from_str(&t).unwrap())
        .unwrap_or(serde_json::Value::Null);
    let docs = if ok {
        docs(&out.join("train.txt"))
    } else {
        vec![]
    };
    (ok, log, docs, m)
}

pub(in super::super) fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

pub(in super::super) const NAMES: [&str; 4] = ["train.txt", "val.txt", "test.txt", "manifest.json"];

pub(in super::super) fn snapshot(out: &Path) -> Vec<Vec<u8>> {
    NAMES
        .iter()
        .map(|n| std::fs::read(out.join(n)).unwrap())
        .collect()
}
