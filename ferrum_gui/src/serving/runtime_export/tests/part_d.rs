use super::*;

#[test]
fn cancel_before_the_tool_starts_and_form_validation() {
    let d = tmp("validate");
    let marker = d.join("ran");
    let tool = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let lms_tool = fake(&d, "lms", &format!("touch {}", s(&marker)));
    let model = header_gguf(&d, "m.gguf", "gpt2", 8);
    for p in [ollama(&model, &tool), lmstudio(&model, &lms_tool)] {
        assert_eq!(
            do_export(&p, &|| true).unwrap_err(),
            slm_cli::runtime_export::CANCELLED
        );
    }
    assert!(!marker.exists());
    for name in ["", "  ", "-rf", "a b", "../x", "x;y", ".hidden"] {
        let p = RuntimeParams {
            name: name.into(),
            ..ollama(&model, &tool)
        };
        let err = do_preview(&p).unwrap_err();
        let ok = err.contains("not a usable model name") || name.trim().is_empty();
        assert!(ok, "{name:?}: {err}");
        assert!(do_export(&p, &|| false).is_err(), "{name:?}");
    }
    for ok in ["ferrum", "me/ferrum:latest", "a.b_c-d"] {
        let p = RuntimeParams {
            name: ok.into(),
            ..ollama(&model, &tool)
        };
        assert!(do_preview(&p).is_ok(), "{ok}");
    }
    let missing_tool = RuntimeParams {
        bin: s(&d.join("nope")),
        ..ollama(&model, &tool)
    };
    assert!(do_export(&missing_tool, &|| false)
        .unwrap_err()
        .contains("does not exist"));
    let missing_model = ollama(&d.join("nope.gguf"), &tool);
    assert!(do_preview(&missing_model)
        .unwrap_err()
        .contains("does not exist"));
    let dev = ollama(Path::new("/dev/null"), &tool);
    assert!(do_preview(&dev).unwrap_err().contains("not allowed"));
    let dash = RuntimeParams {
        repo: "-x/y".into(),
        ..lmstudio(&model, &lms_tool)
    };
    assert!(do_preview(&dash).unwrap_err().contains("not a usable repo"));
    assert!(!marker.exists());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn a_preview_without_a_tool_path_looks_the_tool_up_and_reports_what_it_found() {
    let d = tmp("lookup");
    let model = header_gguf(&d, "m.gguf", "gpt2", 8);
    for target in [Target::Ollama, Target::Lmstudio] {
        let p = RuntimeParams {
            target,
            bin: String::new(),
            ..ollama(&model, &d)
        };
        // Whether the tool is installed here is not the test's business: exactly one of the
        // two answers is given.
        let r = do_preview(&p).unwrap();
        assert!(r.tool.is_some() != r.tool_error.is_some(), "{r:?}");
    }
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn the_tool_found_or_the_reason_for_none_is_recorded() {
    let mut r = base(&ollama(Path::new("m.gguf"), Path::new("t")));
    record_tool(&mut r, Ok(PathBuf::from("/usr/bin/ollama")));
    assert_eq!(
        (r.tool.as_deref(), r.tool_error.as_deref()),
        (Some("/usr/bin/ollama"), None)
    );
    let mut r = base(&ollama(Path::new("m.gguf"), Path::new("t")));
    record_tool(&mut r, Err("cannot find 'ollama'".into()));
    assert_eq!(
        (r.tool.as_deref(), r.tool_error.as_deref()),
        (None, Some("cannot find 'ollama'"))
    );
}
