use super::*;

#[test]
fn absolute_checked_rejects_control_chars_and_unix_backslash() {
    let d = tmp("ol_ctrl");
    for bad in ["cr\r.gguf", "tab\t.gguf"] {
        let e = modelfile_for(&d.join(bad)).err().unwrap();
        assert!(e.contains("cannot quote"), "{bad:?}: {e}");
    }
    #[cfg(not(windows))]
    {
        let e = modelfile_for(&d.join("back\\slash.gguf")).err().unwrap();
        assert!(e.contains("cannot quote"), "{e}");
    }
}

#[test]
fn ollama_run_validates_model_name() {
    let d = tmp("ol_name");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    for bad in ["", "-flag", "../evil", "a\\b", "a\nb", "a\rb"] {
        let e = ollama_run(&model, bad, None, &|| false).unwrap_err();
        assert!(e.contains("invalid Ollama model name"), "{bad:?}: {e}");
    }
    assert!(validate_ollama_name("ferrum-x").is_ok());
    assert!(validate_ollama_name("user/model:latest").is_ok());
}
