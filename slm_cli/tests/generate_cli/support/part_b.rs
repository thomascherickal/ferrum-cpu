use super::*;

// ── training banner, -v progress, --debug, tokenizer reuse (Phase 1A Task 4) ──
pub(in super::super) fn train_with(name: &str, extra: &[&str]) -> (PathBuf, Output) {
    let dir = scratch();
    let c = dir.join(format!("{name}.txt"));
    std::fs::write(
        &c,
        "the cat sat on the mat. the dog sat on the log. ".repeat(60),
    )
    .unwrap();
    let m = dir.join(format!("{name}.gguf"));
    let _ = std::fs::remove_file(&m);
    let o = bin()
        .args(["train", c.to_str().unwrap(), m.to_str().unwrap()])
        .args(["--context", "8", "--embed", "16", "--heads", "2"])
        .args(["--blocks", "1", "--hidden", "32", "--batch", "2"])
        .args(["--vocab", "270"])
        .args(extra)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    (m, o)
}

pub(in super::super) fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}
