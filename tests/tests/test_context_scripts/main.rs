#![forbid(unsafe_code)]
#![cfg(unix)]
//! `scripts/statusline.sh` and `scripts/handoff_check.sh`: the AGENTS.md rule 17 trigger.
//! Runs the real scripts under bash; skips with a printed reason when jq is missing.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .into()
}

fn have_jq() -> bool {
    let ok = Command::new("jq")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("SKIP: jq is not installed");
    }
    ok
}

fn tmp(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("ferrum_cpu_ctx_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join(".superpowers")).unwrap();
    d
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn write(d: &Path, file: &str, key: &str, v: f64, age: u64) {
    let body = format!("{{\"{key}\": {v}, \"written_at\": {}}}", now() - age);
    std::fs::write(d.join(".superpowers").join(file), body).unwrap();
}

fn run(script: &str, cwd: &Path, args: &[&str], envs: &[(&str, &str)], stdin: &str) -> String {
    let mut c = Command::new("bash");
    c.arg(repo().join("scripts").join(script))
        .args(args)
        .current_dir(cwd);
    c.env("CLAUDE_PROJECT_DIR", cwd)
        .env("FERRUM_STATUSLINE_DELEGATE", cwd.join("none"));
    let mut ch = c
        .envs(envs.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    ch.stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let out = ch.wait_with_output().unwrap();
    assert!(out.status.success(), "{script} must always exit 0");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn hook(d: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    run("handoff_check.sh", d, args, envs, "")
}

mod part_a;
mod part_b;
