use super::*;

#[test]
fn a_preview_shows_the_exact_modelfile_and_command_and_starts_nothing() {
    let d = tmp("preview");
    let marker = d.join("ran");
    let tool = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let model = header_gguf(&d, "m.gguf", "gpt2", 64);
    let r = do_preview(&ollama(&model, &tool)).unwrap();
    assert!(!r.ran && r.written.is_none() && r.output.is_empty());
    assert_eq!(
        r.modelfile.as_deref(),
        Some(
            slm_cli::runtime_export::modelfile_for(&model)
                .unwrap()
                .as_str()
        )
    );
    let m = r.modelfile.unwrap();
    assert!(
        m.contains(&format!("FROM \"{}\"", s(&model)))
            && m.contains("PARAMETER stop \"<|endoftext|>\"")
    );
    assert_eq!(r.tool.as_deref(), Some(s(&tool).as_str()));
    assert_eq!(
        r.commands,
        vec![format!(
            "{} create ferrum-x -f \"<temporary Modelfile>\"",
            s(&tool)
        )]
    );
    let lm = lms(&d);
    let r = do_preview(&lmstudio(&model, &lm)).unwrap();
    assert!(r.modelfile.is_none() && r.key.is_none());
    assert_eq!(r.commands.len(), 2);
    assert!(
        r.commands[0].contains("--user-repo ferrum/m "),
        "the default repo is ferrum/<stem>: {:?}",
        r.commands
    );
    assert!(
        !marker.exists() && !d.join("args").exists(),
        "nothing was run"
    );
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn write_modelfile_only_writes_the_file_and_runs_nothing() {
    let d = tmp("mfonly");
    let marker = d.join("ran");
    let tool = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let model = header_gguf(&d, "m.gguf", "gpt2", 48);
    let out = d.join("sub-not-yet/x.Modelfile");
    let p = RuntimeParams {
        modelfile_out: s(&d.join("x.Modelfile")),
        ..ollama(&model, &tool)
    };
    let r = do_export(&p, &|| false).unwrap();
    assert!(!r.ran && r.output.is_empty());
    assert_eq!(
        std::fs::read_to_string(d.join("x.Modelfile")).unwrap(),
        r.modelfile.clone().unwrap()
    );
    assert_eq!(
        r.written.as_deref(),
        Some(s(&d.join("x.Modelfile")).as_str())
    );
    assert!(r.modelfile.unwrap().contains("PARAMETER num_ctx 48"));
    assert!(r.summary.starts_with("wrote ") && r.summary.ends_with("nothing was run"));
    assert!(!marker.exists());
    // A directory that does not exist is an error naming the path; the guard refuses /proc.
    let bad = RuntimeParams {
        modelfile_out: s(&out),
        ..ollama(&model, &tool)
    };
    assert!(do_export(&bad, &|| false)
        .unwrap_err()
        .contains("x.Modelfile"));
    let dev = RuntimeParams {
        modelfile_out: "/proc/x".into(),
        ..ollama(&model, &tool)
    };
    assert!(do_export(&dev, &|| false)
        .unwrap_err()
        .contains("not allowed"));
    let _ = std::fs::remove_dir_all(d);
}
