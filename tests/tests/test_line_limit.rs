#![forbid(unsafe_code)]
//! AGENTS.md rule 22: no source or test file over 100 lines. Files that were over on
//! 2026-11-30 are listed in `tests/line-limit-allowlist.txt` with their length then as a
//! ceiling; they may shrink but never grow. A file under the limit must leave the list.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const LIMIT: usize = 100;
const EXTS: [&str; 4] = ["rs", "js", "sh", "py"];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .into()
}

fn allowlist() -> BTreeMap<String, usize> {
    let text = std::fs::read_to_string(repo().join("tests/line-limit-allowlist.txt")).unwrap();
    parse(&text)
}

/// `<lines> <path>` per line; `#` comments and blank lines are skipped.
fn parse(text: &str) -> BTreeMap<String, usize> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (n, p) = l.split_once(' ').expect("`<lines> <path>`");
            (p.trim().to_string(), n.parse().expect("line count"))
        })
        .collect()
}

/// Every violation for the given (path, lines) pairs against the allowlist.
fn violations(files: &[(String, usize)], allow: &BTreeMap<String, usize>) -> Vec<String> {
    let mut out = Vec::new();
    for (path, n) in files {
        match allow.get(path) {
            None if *n > LIMIT => out.push(format!("{path}: {n} lines > {LIMIT}")),
            Some(&cap) if *n > cap => out.push(format!("{path}: grew to {n} (ceiling {cap})")),
            Some(_) if *n <= LIMIT => out.push(format!("{path}: now {n}, remove from allowlist")),
            _ => {}
        }
    }
    let seen: Vec<&String> = files.iter().map(|(p, _)| p).collect();
    for p in allow.keys().filter(|p| !seen.contains(p)) {
        out.push(format!("{p}: gone, remove from allowlist"));
    }
    out
}

fn tracked() -> Vec<(String, usize)> {
    let out = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(repo())
        .output()
        .expect("git ls-files");
    String::from_utf8(out.stdout)
        .unwrap()
        .split('\0')
        .filter(|p| EXTS.iter().any(|e| p.ends_with(&format!(".{e}"))))
        .filter_map(|p| {
            let text = std::fs::read_to_string(repo().join(p)).ok()?;
            Some((p.to_string(), text.lines().count()))
        })
        .collect()
}

#[test]
fn no_source_or_test_file_exceeds_its_limit() {
    let files = tracked();
    assert!(files.len() > 100, "git ls-files found too few files");
    let bad = violations(&files, &allowlist());
    assert!(bad.is_empty(), "rule 22 line limit:\n{}", bad.join("\n"));
}

#[test]
fn violations_cover_every_case() {
    let allow = parse("# c\n\n150 a.rs\n120 b.rs\n130 c.rs\n200 gone.rs\n");
    let f = |p: &str, n| (p.to_string(), n);
    let files = [
        f("a.rs", 150),
        f("b.rs", 121),
        f("c.rs", 90),
        f("d.rs", 101),
        f("e.rs", 100),
    ];
    let bad = violations(&files, &allow);
    assert_eq!(
        bad,
        [
            "b.rs: grew to 121 (ceiling 120)",
            "c.rs: now 90, remove from allowlist",
            "d.rs: 101 lines > 100",
            "gone.rs: gone, remove from allowlist",
        ]
    );
}
