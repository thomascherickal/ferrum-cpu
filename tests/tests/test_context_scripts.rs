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

#[test]
fn statusline_records_both_figures_and_survives_garbage() {
    if !have_jq() {
        return;
    }
    let d = tmp("sl");
    let json = format!(
        r#"{{"cwd":"{}","context_window":{{"remaining_percentage":37.5}},"rate_limits":{{"five_hour":{{"used_percentage":42}}}}}}"#,
        d.display()
    );
    assert_eq!(
        run("statusline.sh", &d, &[], &[], &json),
        "ctx 62.5% 5h 42%"
    );
    let usage = std::fs::read_to_string(d.join(".superpowers/usage.json")).unwrap();
    assert!(
        usage.contains("\"five_hour_used_percentage\": 42"),
        "{usage}"
    );
    let ctx = std::fs::read_to_string(d.join(".superpowers/context.json")).unwrap();
    assert!(ctx.contains("62.5"), "{ctx}");
    assert_eq!(
        run("statusline.sh", &d, &[], &[], "not json {{"),
        "ctx ?% 5h ?%"
    );
}

#[test]
fn hook_fires_once_at_98_on_either_figure_and_rearms_below_90() {
    if !have_jq() {
        return;
    }
    let d = tmp("hk");
    assert_eq!(hook(&d, &[], &[]), "", "no figure");
    write(&d, "usage.json", "five_hour_used_percentage", 97.9, 0);
    assert_eq!(hook(&d, &[], &[]), "", "just under");
    write(&d, "context.json", "context_used_percentage", 98.0, 0);
    let out = hook(&d, &[], &[]);
    assert!(
        out.contains("HANDOFF.md") && out.contains("rule 17") && out.contains("PostToolUse"),
        "{out}"
    );
    assert_eq!(hook(&d, &[], &[]), "", "latched: no second nag");
    write(&d, "context.json", "context_used_percentage", 10.0, 0);
    write(&d, "usage.json", "five_hour_used_percentage", 50.0, 0);
    assert_eq!(hook(&d, &[], &[]), "");
    write(&d, "usage.json", "five_hour_used_percentage", 99.0, 0);
    assert!(
        hook(&d, &["UserPromptSubmit"], &[]).contains("UserPromptSubmit"),
        "re-armed"
    );
}

#[test]
fn hook_ignores_stale_or_garbage_figures_and_honours_overrides() {
    if !have_jq() {
        return;
    }
    let d = tmp("hk2");
    write(&d, "usage.json", "five_hour_used_percentage", 99.0, 3600);
    assert_eq!(hook(&d, &[], &[]), "", "stale");
    assert!(hook(&d, &[], &[("HANDOFF_MAX_AGE", "7200")]).contains("HANDOFF.md"));
    std::fs::write(d.join(".superpowers/usage.json"), "{{ nope").unwrap();
    assert_eq!(hook(&d, &[], &[]), "", "garbage");
    write(&d, "context.json", "context_used_percentage", 10.0, 0);
    assert_eq!(
        hook(&d, &[], &[]),
        "",
        "re-arm the latch the 7200 s run set"
    );
    write(&d, "context.json", "context_used_percentage", 80.0, 0);
    assert!(hook(&d, &[], &[("HANDOFF_AT", "75")]).contains("75%"));
}

/// Every command in `.claude/settings.json` must succeed from any directory.
#[test]
fn settings_commands_succeed_inside_and_outside_the_repo() {
    let text = std::fs::read_to_string(repo().join(".claude/settings.json")).unwrap();
    let cmds: Vec<String> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("\"command\": "))
        .map(|c| {
            let c = c.trim_end_matches(',');
            c[1..c.len() - 1].replace("\\\"", "\"")
        })
        .collect();
    assert_eq!(cmds.len(), 3, "status line and two hooks");
    let elsewhere = tmp("cwd");
    for cwd in [repo(), elsewhere.clone()] {
        for c in &cmds {
            let mut ch = Command::new("bash")
                .args(["-c", c])
                .current_dir(&cwd)
                .env("CLAUDE_PROJECT_DIR", &elsewhere)
                .env("FERRUM_STATUSLINE_DELEGATE", elsewhere.join("none"))
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            ch.stdin.take().unwrap().write_all(b"{}").unwrap();
            assert!(ch.wait().unwrap().success(), "{c} in {}", cwd.display());
        }
    }
}
