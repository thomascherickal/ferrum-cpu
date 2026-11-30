use super::*;

#[test]
fn modelfile_uses_absolute_quoted_path() {
    let m = ollama_modelfile(Path::new("/tmp/my model.gguf"), &summary(64));
    assert!(m.contains("FROM \"/tmp/my model.gguf\"\n"), "{m}");
    assert!(m.contains("TEMPLATE \"{{ .Prompt }}\"\n"), "{m}");
    assert!(m.contains("PARAMETER stop \"<|endoftext|>\"\n"), "{m}");
    assert!(m.contains("PARAMETER temperature 0.8\n"), "{m}");
    assert!(m.contains("PARAMETER num_ctx 64\n"), "{m}");
}

#[test]
fn modelfile_for_makes_relative_paths_absolute_and_rejects_quotes() {
    let d = tmp("mf");
    let p = gguf(&d, "a b.gguf", Some("gpt2"), Some(32));
    let m = modelfile_for(&p).unwrap();
    assert!(
        m.contains(&format!("FROM \"{}\"", s(&p))) && m.contains("num_ctx 32"),
        "{m}"
    );
    let rel = Path::new("Cargo.toml");
    let e = modelfile_for(rel).err().unwrap();
    assert!(
        e.contains(std::env::current_dir().unwrap().to_str().unwrap()),
        "{e}"
    );
    for bad in ["q\"uote.gguf", "new\nline.gguf"] {
        let e = modelfile_for(&d.join(bad)).err().unwrap();
        assert!(e.contains("cannot quote"), "{e}");
    }
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_ollama_runs_create_with_a_modelfile() {
    let d = tmp("ol_ok");
    let model = gguf(&d, "my model.gguf", Some("gpt2"), Some(64));
    let tool = fake(
        &d,
        "ollama",
        &format!("echo \"$@\" > {0}/args; cp \"$4\" {0}/seen", s(&d)),
    );
    export_ollama(&model, "ferrum-x", Some(s(&tool))).unwrap();
    let args = std::fs::read_to_string(d.join("args")).unwrap();
    assert!(
        args.starts_with("create ferrum-x -f ") && args.contains("ferrum-x.Modelfile"),
        "{args}"
    );
    let seen = std::fs::read_to_string(d.join("seen")).unwrap();
    assert!(seen.contains(&format!("FROM \"{}\"", s(&model))), "{seen}");
    assert!(seen.contains("num_ctx 64"), "{seen}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_ollama_down_says_ollama_serve() {
    let d = tmp("ol_down");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = fake(&d, "ollama", "echo 'Error: connection refused' >&2; exit 1");
    let e = export_ollama(&model, "n", Some(s(&tool))).unwrap_err();
    assert!(
        e.contains("ollama serve") && e.contains("connection refused"),
        "{e}"
    );
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_ollama_other_failure_has_no_serve_hint() {
    let d = tmp("ol_fail");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = fake(&d, "ollama", "echo 'bad modelfile' >&2; exit 1");
    let e = export_ollama(&model, "n/with/slash", Some(s(&tool))).unwrap_err();
    assert!(
        e.contains("bad modelfile") && !e.contains("ollama serve"),
        "{e}"
    );
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_ollama_refuses_before_running_any_tool() {
    let d = tmp("ol_refuse");
    let marker = d.join("ran");
    let tool = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let bad = gguf(&d, "f.gguf", Some("ferrum"), Some(8));
    let e = export_ollama(&bad, "n", Some(s(&tool))).unwrap_err();
    assert!(e.contains("not runnable in llama.cpp"), "{e}");
    assert!(!marker.exists());
}
