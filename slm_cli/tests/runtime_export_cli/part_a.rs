use super::*;

#[test]
fn spaced_link_survives_a_stale_dir_and_cleans_up() {
    let target = std::env::temp_dir().join(format!("ferrum_e1_target_{}", std::process::id()));
    std::fs::write(&target, b"x").unwrap();
    let (first, link1) = spaced_link("stale", &target);
    let dir = first.0.clone();
    std::mem::forget(first); // simulate a crashed run that never cleaned up
    assert!(link1.exists());
    let (second, link2) = spaced_link("stale", &target); // same tag + pid -> same dir; must not EEXIST
    assert_eq!(link1, link2);
    assert!(link2.exists());
    drop(second);
    assert!(!dir.exists(), "guard must remove the dir on drop");
    let _ = std::fs::remove_file(&target);
}

#[test]
fn export_lmstudio_then_generate() {
    let _serial = serial();
    let Some(lms) = lms_tool() else { return };
    let Some(want) = llama_reference(&gpt2()) else {
        return;
    };
    let Some(want_plus) = llama_reference_n(&gpt2(), N + 1) else {
        return;
    };
    let model = gpt2();
    let (ok, text) = exporter(
        &[
            "export-lmstudio",
            model.to_str().unwrap(),
            "--repo",
            "ferrum-test/e1gen",
        ],
        &[],
    );
    let id = "ferrum-e1-gen";
    let mut guard = LmStudioImport::new(&lms, "ferrum-test/e1gen");
    assert!(ok, "{text}");
    let key = text
        .split("modelKey '")
        .nth(1)
        .and_then(|r| r.split('\'').next())
        .expect(&text)
        .to_string();
    let ls = Command::new(&lms).args(["ls", "--json"]).output().unwrap();
    assert!(String::from_utf8_lossy(&ls.stdout).contains(&key));
    let load = Command::new(&lms)
        .args(["load", &key, "--gpu", "off", "--identifier", id, "-y"])
        .output()
        .unwrap();
    assert!(
        load.status.success(),
        "{}",
        String::from_utf8_lossy(&load.stderr)
    );
    guard.loaded = Some(id);
    assert!(
        !answers("127.0.0.1:1234"),
        "port 1234 is already in use by a server this test did not start; stop it and rerun"
    );
    let srv = Command::new(&lms)
        .args(["server", "start", "-p", "1234"])
        .output()
        .unwrap();
    assert!(
        srv.status.success(),
        "{}",
        String::from_utf8_lossy(&srv.stderr)
    );
    guard.server_started = true;
    let body = format!(
        r#"{{"model":"{id}","prompt":"{PROMPT}","max_tokens":{},"temperature":0,"repeat_penalty":1.0}}"#,
        N + 1
    );
    let got = json_string_field(
        &curl_post("http://127.0.0.1:1234/v1/completions", &body),
        "text",
    );
    eprintln!("llama.cpp: {want:?} / {want_plus:?}\nlmstudio:  {got:?}");
    assert!(
        matches_any_reference(&got, &[&want, &want_plus]), // llama-completion appends newlines
        "lmstudio {got:?} matches neither {want:?} nor {want_plus:?}"
    );
}

#[test]
fn reference_matching_accepts_either_token_budget_and_nothing_else() {
    let (n, n1) = (" a b\n\n", " a b c\n\n");
    assert!(matches_any_reference(" a b", &[n, n1]));
    assert!(matches_any_reference(" a b c", &[n, n1]));
    assert!(!matches_any_reference(" a b c d", &[n, n1]));
    assert!(!matches_any_reference(" a", &[n, n1]));
    assert!(!matches_any_reference("  ", &["  "])); // empty output is never a pass
}
