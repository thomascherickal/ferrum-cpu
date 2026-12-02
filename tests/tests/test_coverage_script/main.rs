//! `scripts/coverage.sh` guards: unknown flags, no concurrent cargo (OOM on a 15 GB machine),
//! and always `--release` with the low-memory build variables. `cargo` and `pgrep` are fakes.
#![cfg(target_os = "linux")]

// These drive scripts/coverage.sh through bash and POSIX tools: developer tooling, Linux only.
use std::os::unix::fs::PermissionsExt;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fake(dir: &Path, name: &str, body: &str) {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/bash\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Runs the script with fakes first on PATH; `pgrep_out` is what the fake pgrep prints.
fn run(tag: &str, args: &[&str], pgrep_out: &str) -> (Output, PathBuf) {
    run_with(tag, args, pgrep_out, "", &[])
}

/// `cargo_extra` runs after the fake cargo logs its call (use it to fail); `node` installs a fake node.
fn run_with(
    tag: &str,
    args: &[&str],
    pgrep_out: &str,
    cargo_extra: &str,
    envs: &[(&str, &str)],
) -> (Output, PathBuf) {
    let d = std::env::temp_dir().join(format!("ferrum_cov_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let log = d.join("cargo.log");
    fake(
        &d,
        "cargo",
        &format!(
            "echo \"ARGS: $*\" >> {l}\nenv | grep '^CARGO_' >> {l}\n{x}",
            l = log.display(),
            x = cargo_extra
        ),
    );
    fake(&d, "pgrep", &format!("echo '{pgrep_out}'"));
    let path = format!("{}:{}", d.display(), std::env::var("PATH").unwrap());
    if let Some((_, body)) = envs.iter().find(|(k, _)| *k == "FAKE_NODE") {
        fake(&d, "node", body);
    }
    let o = Command::new("bash")
        .arg(root().join("scripts/coverage.sh"))
        .args(args)
        .current_dir(root())
        .env("PATH", path)
        .env("FERRUM_COVERAGE_OUT", d.join("out"))
        .envs(envs.iter().filter(|(k, _)| *k != "FAKE_NODE").copied())
        .output()
        .unwrap();
    (o, log)
}

mod part_a;
mod part_b;
