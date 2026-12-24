use super::*;

/// Regression (M16): a PATH holding only `ollama.exe` must be found on Windows.
#[test]
fn scan_path_finds_exe_when_windows() {
    let d = tmp("exe_scan");
    let exe = d.join("ollama.exe");
    std::fs::write(&exe, b"x").unwrap();
    let pv = std::ffi::OsString::from(&d);
    assert_eq!(scan_path(&pv, "ollama", true), Some(exe));
    assert_eq!(scan_path(&pv, "ollama", false), None);
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn find_tool_order() {
    let d = tmp("find");
    let mk = |n: &str| fake(&d, n, "true");
    let (flag, env, path_tool, fb) = (mk("t_flag"), mk("t_env"), mk("mytool"), mk("t_fb"));
    let pv = std::ffi::OsString::from(&d);
    let go =
        |f: Option<&Path>, e: Option<&Path>, pv: Option<&std::ffi::OsStr>, fb: Option<&Path>| {
            find_tool_in(
                f.map(s),
                e.map(s),
                "E",
                pv,
                "mytool",
                fb.map(Path::to_path_buf),
            )
        };
    let all = go(Some(&flag), Some(&env), Some(&pv), Some(&fb)).unwrap();
    assert_eq!(all, flag);
    assert_eq!(go(None, Some(&env), Some(&pv), Some(&fb)).unwrap(), env);
    assert_eq!(go(None, None, Some(&pv), Some(&fb)).unwrap(), path_tool);
    assert_eq!(go(None, None, None, Some(&fb)).unwrap(), fb);
    // An env var that points nowhere falls through, but an explicit --bin fails immediately.
    let gone = d.join("gone");
    assert_eq!(go(None, Some(&gone), Some(&pv), None).unwrap(), path_tool);
    let e = go(Some(&gone), Some(&env), Some(&pv), Some(&fb)).unwrap_err();
    assert!(e.contains("--bin") && e.contains(s(&gone)), "{e}");
}

#[test]
fn find_tool_not_found_lists_all_four_places() {
    let d = tmp("find_none");
    let gone = d.join("gone");
    let e = find_tool_in(
        None,
        Some("/x/envbin"),
        "FERRUM_FOO",
        Some(d.as_os_str()),
        "mytool",
        Some(gone.clone()),
    )
    .unwrap_err();
    for want in [
        "'mytool'",
        "--bin: not set",
        "$FERRUM_FOO: /x/envbin",
        "PATH",
        s(&gone),
    ] {
        assert!(e.contains(want), "{e}");
    }
    let e = find_tool_in(None, None, "FERRUM_FOO", None, "mytool", None).unwrap_err();
    assert!(
        e.contains("--bin: not set") && e.contains("$FERRUM_FOO: not set"),
        "{e}"
    );
    assert!(e.contains("default location: not set"), "{e}");
}

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn find_tool_reads_the_real_env_and_path() {
    let unset = "FERRUM_RX_DEFINITELY_UNSET";
    assert!(std::env::var_os(unset).is_none());
    let e = find_tool(None, unset, "nope-xyz", None).unwrap_err();
    assert!(e.contains("nope-xyz") && e.contains(unset), "{e}");
    if let Some(cargo) = std::env::var_os("CARGO")
        .map(PathBuf::from)
        .filter(|c| c.is_file())
    {
        assert_eq!(find_tool(None, "CARGO", "nope-xyz", None).unwrap(), cargo);
    }
    assert!(find_tool(None, unset, "sh", None).is_ok(), "sh is on PATH");
}

#[test]
fn home_fallback_joins_home() {
    let h = std::env::var_os("HOME").map(PathBuf::from);
    assert_eq!(home_fallback("a/b"), h.map(|h| h.join("a/b")));
}
