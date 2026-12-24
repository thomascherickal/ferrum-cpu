use super::*;

#[test]
fn model_key_scan() {
    let json = concat!(
        "Waking up LM Studio service...\n",
        r#"[{"type":"llm","modelKey":"a/one","path":"pub/repo-a/x.gguf","q":{"name":"Q8_0"},"v":["a{b"]},"#,
        r#"{"modelKey":"ferrum/m","note":"has \" quote and } brace","path":"ferrum/m/m.gguf"},"#,
        r#"{"path":"ferrum/nokey/z.gguf"}]"#
    );
    assert_eq!(
        model_key_for(json, "ferrum/m/m.gguf").as_deref(),
        Some("ferrum/m")
    );
    assert_eq!(
        model_key_for(json, "repo-a/x.gguf").as_deref(),
        Some("a/one")
    );
    assert_eq!(model_key_for(json, "ferrum/other/m.gguf"), None);
    assert_eq!(
        model_key_for(json, "ferrum/nokey/z.gguf"),
        None,
        "match without a modelKey"
    );
    let pretty = "[{\n \"modelKey\": \"p/k\",\n \"path\": \"pub/repo/f.gguf\"\n}]";
    assert_eq!(model_key_for(pretty, "repo/f.gguf").as_deref(), Some("p/k"));
    assert_eq!(
        model_key_for(pretty, "po/f.gguf"),
        None,
        "not on a / boundary"
    );
    assert_eq!(
        model_key_for(pretty, "pub/repo/f.gguf").as_deref(),
        Some("p/k")
    );
    assert_eq!(model_key_for(r#"{"path": 5}"#, "x"), None);
    assert_eq!(model_key_for("", "x"), None);
    assert_eq!(model_key_for("[]", "x"), None);
    assert_eq!(model_key_for("} stray", "x"), None);
    assert_eq!(model_key_for(r#"{"path":"unterminated"#, "x"), None);
    assert_eq!(
        model_key_for(r#"{"path":"a/m.gguf","modelKey":"k"} done"#, "m.gguf").as_deref(),
        Some("k")
    );
}

#[test]
fn model_key_scan_handles_escapes_and_nesting() {
    let json = r#"[{"modelKey":"p/k\"q","path":"pub/r/f.gguf"}]"#;
    assert_eq!(model_key_for(json, "r/f.gguf").as_deref(), Some("p/k\"q"));
    let esc_path = r#"[{"modelKey":"e","path":"pub/we\"ird/f.gguf"}]"#;
    assert_eq!(
        model_key_for(esc_path, "we\"ird/f.gguf").as_deref(),
        Some("e")
    );
    let nested = r#"[{"meta":{"path":"pub/r/f.gguf","modelKey":"wrong"},"path":"other/g.gguf","modelKey":"right"}]"#;
    assert_eq!(model_key_for(nested, "r/f.gguf"), None);
    assert_eq!(
        model_key_for(nested, "other/g.gguf").as_deref(),
        Some("right")
    );
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn lmstudio_preview_lists_both_commands_and_validates_the_repo() {
    let d = tmp("lm_prev");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = lms(&d, "exit 0", "exit 0");
    let p = lmstudio_preview(&model, "ferrum/m", Some(s(&tool))).unwrap();
    assert!(p.modelfile.is_none());
    assert_eq!(p.commands.len(), 2);
    assert!(p.commands[0].starts_with(&format!("{} import -y -l --user-repo ferrum/m ", s(&tool))));
    assert!(
        p.commands[0].ends_with("m.gguf") && p.commands[1] == format!("{} ls --json", s(&tool))
    );
    assert!(!d.join("args").exists(), "a preview never runs the tool");
    assert!(lmstudio_preview(&model, "nope", Some(s(&tool)))
        .err()
        .unwrap()
        .contains("<publisher>/<name>"));
    assert_eq!(default_lmstudio_repo(&model), "ferrum/m");
}

#[test]
fn path_matches_normalizes_windows_separators() {
    assert!(path_matches(
        r"C:\models\ferrum\m\m.gguf",
        "ferrum/m/m.gguf"
    ));
    assert!(path_matches(r"ferrum\m\m.gguf", "ferrum/m/m.gguf"));
    assert!(!path_matches(r"xferrum\m\m.gguf", "ferrum/m/m.gguf"));
    let json = r#"[{"modelKey":"ferrum/m","path":"C:\\lms\\ferrum\\m\\m.gguf"}]"#;
    assert_eq!(
        model_key_for(json, "ferrum/m/m.gguf").as_deref(),
        Some("ferrum/m")
    );
}
