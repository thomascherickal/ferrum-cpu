use super::*;

#[test]
fn the_ollama_run_gives_the_tool_the_same_modelfile_it_reports() {
    let d = tmp("ollama");
    let model = header_gguf(&d, "my model.gguf", "gpt2", 64);
    let tool = fake(
        &d,
        "ollama",
        &format!(
            "echo \"$@\" > {0}/args; cp \"$4\" {0}/seen; echo success",
            s(&d)
        ),
    );
    let r = do_export(&ollama(&model, &tool), &|| false).unwrap();
    assert!(r.ran && r.output.trim() == "success");
    assert_eq!(
        r.summary,
        "exported to Ollama as 'ferrum-x'  (try: ollama run ferrum-x)"
    );
    let seen = std::fs::read_to_string(d.join("seen")).unwrap();
    assert_eq!(
        Some(seen.as_str()),
        r.modelfile.as_deref(),
        "the shown Modelfile is the one used"
    );
    let args = std::fs::read_to_string(d.join("args")).unwrap();
    assert!(
        args.starts_with("create ferrum-x -f ") && r.commands[0].contains("create ferrum-x -f ")
    );
    // The tool failing (the server is down) gives the CLI's hint, and an error is not a run.
    let down_dir = d.join("down");
    std::fs::create_dir_all(&down_dir).unwrap();
    let down = fake(
        &down_dir,
        "ollama",
        "echo 'Error: connection refused' >&2; exit 1",
    );
    let e = do_export(&ollama(&model, &down), &|| false).unwrap_err();
    assert!(
        e.contains("ollama serve") && e.contains("connection refused"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn the_lmstudio_run_imports_and_returns_the_model_key() {
    let d = tmp("lmstudio");
    let model = header_gguf(&d, "m.gguf", "gpt2", 8);
    let tool = lms(&d);
    let r = do_export(&lmstudio(&model, &tool), &|| false).unwrap();
    assert!(r.ran && r.key.as_deref() == Some("ferrum/m"));
    assert_eq!(
        r.summary,
        "imported into LM Studio as modelKey 'ferrum/m'  (try: lms load ferrum/m)"
    );
    assert_eq!(r.commands.len(), 2);
    let args = std::fs::read_to_string(d.join("args")).unwrap();
    assert!(
        args.starts_with("import -y -l --user-repo ferrum/m "),
        "{args}"
    );
    // A repo that is not publisher/name is refused before the tool starts.
    let bad = RuntimeParams {
        repo: "just-a-name".into(),
        ..lmstudio(&model, &tool)
    };
    assert!(do_export(&bad, &|| false)
        .unwrap_err()
        .contains("<publisher>/<name>"));
    let _ = std::fs::remove_dir_all(d);
}
