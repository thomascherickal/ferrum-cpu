use super::*;

#[test]
fn coverage_script_rejects_unknown_flag() {
    let (o, _) = run("flag", &["--bogus"], "");
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("usage: scripts/coverage.sh"));
}

#[test]
fn coverage_script_refuses_concurrent_cargo() {
    let (o, _) = run("busy", &["--rust"], "4242");
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("another cargo process is running"));
}

#[test]
fn coverage_script_rejects_non_numeric_floor() {
    let (o, _) = run("nan", &["--rust", "--fail-under", "abc"], "");
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn coverage_script_passes_release_and_low_memory_env() {
    let (o, log) = run("env", &["--rust", "--fail-under", "42"], "");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let l = std::fs::read_to_string(log).unwrap();
    for want in [
        "llvm-cov",
        "--release",
        "--fail-under-lines 42",
        "--ignore-filename-regex",
        "llvm-cov report",
        "CARGO_BUILD_JOBS=3",
        "CARGO_PROFILE_RELEASE_LTO=off",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16",
    ] {
        assert!(l.contains(want), "missing {want}: {l}");
    }
}

#[test]
fn coverage_script_writes_missing_lines_even_below_the_floor() {
    // the first llvm-cov call (the gate) fails; the report call must still happen, and the script must fail
    let (o, log) = run_with(
        "below",
        &["--rust"],
        "",
        "case \"$*\" in *report*) ;; *) exit 1;; esac",
        &[],
    );
    assert!(!o.status.success());
    let l = std::fs::read_to_string(log).unwrap();
    assert!(l.contains("llvm-cov report"), "{l}");
}

#[test]
fn js_guard_is_not_satisfied_by_a_longer_file_name() {
    // fake node lists every ui file except app.js; testapp.js must not stand in for it
    let (o, _) = run_with(
        "js",
        &["--js", "--fail-under", "0"],
        "",
        "",
        &[
            ("FERRUM_JS_DIRS", "ferrum_gui/ui"),
            (
                "FAKE_NODE",
                "for f in $(find . -name '*.js'); do f=${f##*/}; [ \"$f\" = app.js ] || echo \"i $f | 100\"; done",
            ),
        ],
    );
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("not in the coverage report: ferrum_gui/ui/core/app.js"),
        "{err}"
    );
    assert!(
        !err.contains("report: ferrum_gui/ui/tests/testapp.js"),
        "{err}"
    );
}
