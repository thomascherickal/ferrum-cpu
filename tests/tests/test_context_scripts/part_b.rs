use super::*;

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
