use super::*;

#[test]
fn bin_ok_requires_matching_tool_name() {
    assert!(bin_ok(Target::Ollama, Path::new("/usr/bin/ollama")).is_ok());
    assert!(bin_ok(Target::Ollama, Path::new("C:/Tools/OLLAMA.EXE")).is_ok());
    assert!(bin_ok(Target::Lmstudio, Path::new("/usr/local/bin/lms")).is_ok());
    assert!(bin_ok(Target::Lmstudio, Path::new("C:/Tools/LMS.EXE")).is_ok());

    for bad in ["/bin/sh", "/usr/bin/lms", "/tmp/evil"] {
        assert!(
            bin_ok(Target::Ollama, Path::new(bad))
                .unwrap_err()
                .contains("ollama"),
            "{bad}"
        );
    }
    for bad in ["/bin/sh", "/usr/bin/ollama", "/tmp/evil"] {
        assert!(
            bin_ok(Target::Lmstudio, Path::new(bad))
                .unwrap_err()
                .contains("lms"),
            "{bad}"
        );
    }
}

#[test]
fn export_refuses_arbitrary_binary_and_unsafe_lmstudio_repos() {
    let d = tmp("sec");
    let marker = d.join("ran");
    let evil = fake(&d, "evil", &format!("touch {}", s(&marker)));
    let lms_tool = fake(&d, "lms", &format!("touch {}", s(&marker)));
    let model = header_gguf(&d, "m.gguf", "gpt2", 8);

    assert!(do_export(&ollama(&model, &evil), &|| false)
        .unwrap_err()
        .contains("ollama"));
    assert!(do_export(&lmstudio(&model, &evil), &|| false)
        .unwrap_err()
        .contains("lms"));

    for bad in [
        "-x/y", "/a/b", ".a/b", "a/../b", "a b/c", "a/b\nc", "a/b?q=1",
    ] {
        let p = RuntimeParams {
            repo: bad.into(),
            ..lmstudio(&model, &lms_tool)
        };
        assert!(
            do_preview(&p).unwrap_err().contains("not a usable repo"),
            "{bad:?}"
        );
    }
    assert!(repo_ok("ferrum/my-model_1.0").is_ok());
    assert!(!marker.exists());
    let _ = std::fs::remove_dir_all(d);
}
