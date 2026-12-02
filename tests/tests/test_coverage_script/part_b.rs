use super::*;

#[test]
fn js_coverage_leaves_the_test_harnesses_out() {
    // fake node lists every ui file except the *_harness.js helpers, then prints its arguments:
    // the guard must not ask for the harnesses, and node must be told to exclude them
    let (o, _) = run_with(
        "harness",
        &["--js", "--fail-under", "0"],
        "",
        "",
        &[
            ("FERRUM_JS_DIRS", "ferrum_gui/ui"),
            (
                "FAKE_NODE",
                "for f in $(find . -name '*.js'); do f=${f##*/}; case $f in *_harness.js) ;; *) echo \"i $f | 100\";; esac; done; echo \"ARGS: $*\"",
            ),
        ],
    );
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{err}");
    assert!(!err.contains("not in the coverage report"), "{err}");
    assert!(
        err.contains("--test-coverage-exclude=**/*_harness.js"),
        "{err}"
    );
}
