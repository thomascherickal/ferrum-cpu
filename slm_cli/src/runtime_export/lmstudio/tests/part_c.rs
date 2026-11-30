use super::*;

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_lmstudio_waits_for_a_lagging_listing() {
    let d = tmp("lm_lag");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let ls = format!(
        "n=$(cat {0}/n 2>/dev/null || echo 0); echo $((n+1)) > {0}/n; \
         if [ $n -ge 2 ]; then cat {0}/ls.json; else echo '[]'; fi",
        s(&d)
    );
    let tool = lms(&d, "exit 0", &ls);
    let key = export_lmstudio_with(&model, "ferrum/m", Some(s(&tool)), 5, ZERO).unwrap();
    assert_eq!(key, "ferrum/m");
    assert_eq!(std::fs::read_to_string(d.join("n")).unwrap().trim(), "3");
    std::fs::remove_file(d.join("n")).unwrap();
    let e = export_lmstudio_with(&model, "ferrum/m", Some(s(&tool)), 2, ZERO).unwrap_err();
    assert!(e.contains("still be indexing"), "{e}");
    std::fs::remove_file(d.join("n")).unwrap();
    assert!(export_lmstudio_with(&model, "ferrum/m", Some(s(&tool)), 0, ZERO).is_err());
    assert_eq!(std::fs::read_to_string(d.join("n")).unwrap().trim(), "1");
}

#[test]
fn export_lmstudio_spawn_error() {
    let d = tmp("lm_spawn");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let noexec = d.join("noexec");
    std::fs::write(&noexec, "x").unwrap();
    let e = export_lmstudio(&model, "ferrum/m", Some(s(&noexec))).unwrap_err();
    assert!(e.contains("cannot run"), "{e}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_lmstudio_validates_repo_and_model() {
    let d = tmp("lm_val");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let marker = d.join("ran");
    let tool = fake(&d, "lms", &format!("touch {}", s(&marker)));
    for repo in ["noslash", "/x", "x/", "a/b/c", ""] {
        let e = export_lmstudio(&model, repo, Some(s(&tool))).unwrap_err();
        assert!(e.contains("<publisher>/<name>"), "{repo}: {e}");
    }
    let bad = gguf(&d, "f.gguf", Some("ferrum"), Some(8));
    let e = export_lmstudio(&bad, "ferrum/f", Some(s(&tool))).unwrap_err();
    assert!(e.contains("not runnable in llama.cpp"), "{e}");
    assert!(!marker.exists());
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn cmd_export_lmstudio_paths() {
    let d = tmp("cmd_lm");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(16));
    let ls = r#"echo '[{"modelKey":"K","path":"ferrum/m/m.gguf"}]'"#.to_string();
    let tool = lms(&d, "exit 0", &ls);
    assert!(cmd_export_lmstudio(&[], None, None)
        .unwrap_err()
        .contains("usage:"));
    cmd_export_lmstudio(&v(&[s(&model)]), None, Some(s(&tool))).unwrap();
    assert!(std::fs::read_to_string(d.join("args"))
        .unwrap()
        .contains("--user-repo ferrum/m "));
    cmd_export_lmstudio(&v(&[s(&model)]), Some("ferrum/m"), Some(s(&tool))).unwrap();
    let e = cmd_export_lmstudio(&v(&[s(&model)]), Some("bad"), Some(s(&tool))).unwrap_err();
    assert!(e.contains("<publisher>/<name>"), "{e}");
}
