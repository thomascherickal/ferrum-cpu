use super::*;

#[test]
fn export_ollama_spawn_error() {
    let d = tmp("ol_tool");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let noexec = d.join("noexec");
    std::fs::write(&noexec, "x").unwrap();
    let e = export_ollama(&model, "n", Some(s(&noexec))).unwrap_err();
    assert!(e.contains("cannot run"), "{e}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn ollama_preview_shows_the_modelfile_and_command_and_runs_nothing() {
    let d = tmp("ol_prev");
    let marker = d.join("ran");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(32));
    let tool = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let p = ollama_preview(&model, "ferrum-x", Some(s(&tool))).unwrap();
    assert_eq!(
        p.modelfile.as_deref(),
        Some(modelfile_for(&model).unwrap().as_str())
    );
    assert_eq!(p.tool.as_deref().unwrap(), tool.as_path());
    assert_eq!(
        p.commands,
        vec![format!(
            "{} create ferrum-x -f \"<temporary Modelfile>\"",
            s(&tool)
        )]
    );
    assert!(!marker.exists(), "a preview never runs the tool");
    let p = ollama_preview(&model, "n", Some("/nonexistent/ollama")).unwrap();
    assert!(p.modelfile.is_some() && p.commands[0].contains(" create n -f "));
    let llama = gguf(&d, "l.gguf", Some("llama"), Some(8));
    assert!(ollama_preview(&llama, "n", None)
        .err()
        .unwrap()
        .contains("Manual 9.5"));
}

#[test]
fn write_modelfile_returns_and_writes_the_text() {
    let d = tmp("mf_out");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(48));
    let out = d.join("o.Modelfile");
    let text = write_modelfile(&model, &out).unwrap();
    assert_eq!(std::fs::read_to_string(&out).unwrap(), text);
    assert!(text.contains("PARAMETER num_ctx 48"));
    let e = write_modelfile(&model, &d.join("no/such/dir/o")).unwrap_err();
    assert!(e.contains("o"), "{e}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn ollama_run_reports_details_and_honours_cancel() {
    let d = tmp("ol_run_cancel");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = fake(&d, "ollama", "echo created $2");
    let r = ollama_run(&model, "ferrum-x", Some(s(&tool)), &|| false).unwrap();
    assert!(r.modelfile.starts_with("FROM \""));
    assert!(r
        .command
        .starts_with(&format!("{} create ferrum-x -f ", s(&tool))));
    assert!(r.command.contains("ferrum-x.Modelfile") && r.output.trim() == "created ferrum-x");

    let marker = d.join("ran");
    let ollama = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    assert_eq!(
        ollama_run(&model, "n", Some(s(&ollama)), &|| true)
            .err()
            .unwrap(),
        CANCELLED
    );
    assert!(!marker.exists(), "no tool was started");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn cmd_export_ollama_paths() {
    let d = tmp("cmd_ol");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(16));
    let tool = fake(&d, "ollama", "exit 0");
    assert!(cmd_export_ollama(&v(&["only-one"]), None, None)
        .unwrap_err()
        .contains("usage:"));
    cmd_export_ollama(&v(&[s(&model), "n"]), Some(s(&tool)), None).unwrap();
    let out = d.join("out.Modelfile");
    cmd_export_ollama(&v(&[s(&model), "n"]), Some("/nonexistent"), Some(s(&out))).unwrap();
    assert!(std::fs::read_to_string(&out)
        .unwrap()
        .contains("num_ctx 16"));
    let e = cmd_export_ollama(&v(&[s(&model), "n"]), None, Some("/nonexistent/dir/o")).unwrap_err();
    assert!(e.contains("/nonexistent/dir/o"), "{e}");
    let bad = gguf(&d, "f.gguf", Some("ferrum"), Some(8));
    let e = cmd_export_ollama(&v(&[s(&bad), "n"]), None, Some(s(&out))).unwrap_err();
    assert!(e.contains("not runnable"), "{e}");
}
