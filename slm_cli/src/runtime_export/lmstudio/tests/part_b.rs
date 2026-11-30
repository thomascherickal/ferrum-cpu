use super::*;

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn lmstudio_run_reports_details_and_honours_cancel() {
    let d = tmp("lm_run_cancel");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = lms(&d, "exit 0", &format!("cat {}/ls.json", s(&d)));
    let r = lmstudio_run(&model, "ferrum/m", Some(s(&tool)), &|| false).unwrap();
    assert_eq!(r.key, "ferrum/m");
    assert_eq!(r.commands.len(), 2);

    let marker = d.join("ran");
    let lms_bin = fake(&d, "lms_stop", &format!("touch {}", s(&marker)));
    assert_eq!(
        lmstudio_run(&model, "ferrum/m", Some(s(&lms_bin)), &|| true)
            .err()
            .unwrap(),
        CANCELLED
    );
    assert!(!marker.exists(), "no tool was started");

    let tool = lms(&d, "exit 0", "echo []");
    let calls = std::cell::Cell::new(0);
    let cancel_second = || {
        calls.set(calls.get() + 1);
        calls.get() >= 2
    };
    let e = lmstudio_core(&model, "ferrum/m", Some(s(&tool)), 5, ZERO, &cancel_second).unwrap_err();
    assert!(e.starts_with(CANCELLED) && e.contains("imported"), "{e}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_lmstudio_imports_and_resolves_key() {
    let d = tmp("lm_ok");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let tool = lms(&d, "exit 0", &format!("cat {}/ls.json", s(&d)));
    let key = export_lmstudio(&model, "ferrum/m", Some(s(&tool))).unwrap();
    assert_eq!(key, "ferrum/m");
    let args = std::fs::read_to_string(d.join("args")).unwrap();
    assert!(
        args.starts_with("import -y -l --user-repo ferrum/m ") && args.contains("m.gguf"),
        "{args}"
    );
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_lmstudio_already_imported_is_success() {
    let d = tmp("lm_again");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let ls = format!("cat {}/ls.json", s(&d));
    for import in [
        "echo 'Model already exists' >&2; exit 1",
        "echo Already imported; exit 0",
    ] {
        let tool = lms(&d, import, &ls);
        assert_eq!(
            export_lmstudio(&model, "ferrum/m", Some(s(&tool))).unwrap(),
            "ferrum/m"
        );
    }
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn export_lmstudio_failures() {
    let d = tmp("lm_fail");
    let model = gguf(&d, "m.gguf", Some("gpt2"), Some(8));
    let ls = format!("cat {}/ls.json", s(&d));
    let tool = lms(&d, "echo disk full >&2; exit 1", &ls);
    let e = export_lmstudio(&model, "ferrum/m", Some(s(&tool))).unwrap_err();
    assert!(
        e.contains("`lms import` failed") && e.contains("disk full"),
        "{e}"
    );
    let tool = lms(&d, "exit 0", "echo daemon down >&2; exit 1");
    let e = export_lmstudio(&model, "ferrum/m", Some(s(&tool))).unwrap_err();
    assert!(
        e.contains("`lms ls --json` failed") && e.contains("daemon down"),
        "{e}"
    );
    let tool = lms(&d, "exit 0", "echo '[]'");
    let e = export_lmstudio_with(&model, "ferrum/m", Some(s(&tool)), 2, ZERO).unwrap_err();
    assert!(
        e.contains("no entry whose path ends with ferrum/m/m.gguf"),
        "{e}"
    );
}
