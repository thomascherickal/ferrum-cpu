use super::*;

#[test]
fn export_lmstudio_is_idempotent() {
    let _serial = serial();
    if let Some(lms) = lms_tool() {
        let _guard = LmStudioImport::new(&lms, "ferrum-test/e1idem");
        let model = gpt2();
        for round in 0..2 {
            let (ok, text) = exporter(
                &[
                    "export-lmstudio",
                    model.to_str().unwrap(),
                    "--repo",
                    "ferrum-test/e1idem",
                ],
                &[],
            );
            assert!(ok, "lmstudio round {round}: {text}");
        }
    }
}

#[test]
fn cli_refuses_non_runnable_gguf_and_writes_modelfile() {
    let dir = std::env::temp_dir().join(format!("ferrum_e1_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = TmpDir(dir.clone()); // removed even if an assertion panics
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("ferrum".into()));
    let bad = dir.join("generic.gguf");
    std::fs::write(&bad, b.into_bytes()).unwrap();
    for cmd in [["export-ollama", "n"], ["export-lmstudio", "--"]] {
        let args: Vec<&str> = if cmd[0] == "export-ollama" {
            vec![cmd[0], bad.to_str().unwrap(), "n"]
        } else {
            vec![cmd[0], bad.to_str().unwrap()]
        };
        let (ok, text) = exporter(&args, &[]);
        assert!(!ok && text.contains("not runnable in llama.cpp"), "{text}");
    }
    let Some(model) = gpt2_or_skip() else { return };
    let out = dir.join("m.Modelfile");
    let (ok, text) = exporter(
        &[
            "export-ollama",
            model.to_str().unwrap(),
            "n",
            "--modelfile-only",
            out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(ok, "{text}");
    let mf = std::fs::read_to_string(&out).unwrap();
    assert!(
        mf.contains("num_ctx 1024") && mf.contains("FROM \""),
        "{mf}"
    );
    let (ok, text) = exporter(&["export-ollama", "only-one-arg"], &[]);
    assert!(!ok && text.contains("usage:"), "{text}");
}

#[test]
fn require_runtimes_turns_skip_into_failure() {
    assert_eq!(require_or_skip_with(Ok::<_, String>(7), true), Some(7));
    assert_eq!(require_or_skip_with(Ok::<_, String>(7), false), Some(7));
    assert_eq!(
        require_or_skip_with(Err::<u8, _>("nope".into()), false),
        None
    );
    let r = std::panic::catch_unwind(|| require_or_skip_with(Err::<u8, _>("nope".into()), true));
    assert!(
        r.is_err(),
        "a missing tool must fail when FERRUM_REQUIRE_RUNTIMES=1"
    );
    // The env-var reader (pure, so no process-wide env mutation) and the finder.
    assert!(is_required(Some("1")));
    assert!(!is_required(Some("0")) && !is_required(Some("")) && !is_required(None));
    assert!(tool("FERRUM_NO_SUCH_ENV", "no-such-tool-xyz", "nowhere").is_err());
    // A tool every OS has on PATH (Windows has no `sh`).
    let present = if cfg!(windows) { "cmd.exe" } else { "sh" };
    assert!(tool("FERRUM_NO_SUCH_ENV", present, "nowhere").is_ok());
}
