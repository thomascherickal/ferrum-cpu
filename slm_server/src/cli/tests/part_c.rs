use super::*;

#[test]
fn unknown_flag() {
    let e = parse_args(&a(&["--model", "m", "--bogus", "1"])).unwrap_err();
    assert!(
        e.contains("unknown flag --bogus") && e.contains("--max-body"),
        "{e}"
    );
}

#[test]
fn stray_positional() {
    let e = parse_args(&a(&["model.gguf"])).unwrap_err();
    assert_eq!(e, "unexpected argument 'model.gguf'");
}

#[test]
fn missing_value() {
    assert_eq!(
        parse_args(&a(&["--model", "m", "--port"])).unwrap_err(),
        "--port needs a value"
    );
}

#[test]
fn bad_value_for_each_numeric_flag() {
    for f in [
        "--port",
        "--max-batch",
        "--max-chars",
        "--max-body",
        "--max-tokens",
    ] {
        let e = parse_args(&a(&["--model", "m", f, "x"])).unwrap_err();
        assert_eq!(e, format!("{f}: cannot parse 'x'"));
    }
    // out of range for u16
    assert!(parse_args(&a(&["--model", "m", "--port", "70000"])).is_err());
}

#[test]
fn model_dash_h_is_not_a_path() {
    // regression: `--model -h` used to load a model file named "-h" (and `-h` is never help there)
    for f in ["--model", "--host"] {
        let e = parse_args(&a(&[f, "-h"])).unwrap_err();
        assert_eq!(e, format!("{f} needs a value"));
    }
    let e = parse_args(&a(&["--model", "m", "--port", "-1"])).unwrap_err();
    assert_eq!(e, "--port needs a value");
}

#[test]
fn flag_value_starting_with_dashes_is_missing_value() {
    let e = parse_args(&a(&["--model", "--port", "1"])).unwrap_err();
    assert_eq!(e, "--model needs a value");
}

#[test]
fn help_flags() {
    for h in ["--help", "-h"] {
        assert_eq!(super::super::parse_args(&a(&[h])), Ok(Parsed::Help));
        assert_eq!(
            super::super::parse_args(&a(&["--model", "m", h])),
            Ok(Parsed::Help)
        );
    }
    assert_eq!(parse_args(&a(&["-h"])).unwrap_err(), "help");
    for v in ["--version", "-V"] {
        assert_eq!(super::super::parse_args(&a(&[v])), Ok(Parsed::Version));
        assert_eq!(parse_args(&a(&[v])).unwrap_err(), "version");
    }
    // a lone `-x` is not a flag
    assert!(parse_args(&a(&["-x"])).unwrap_err().contains("unexpected"));
}

#[test]
fn duplicate_flag_last_wins() {
    let c = parse_args(&a(&[
        "--model", "a", "--model", "b", "--port", "1", "--port", "2",
    ]))
    .unwrap();
    assert_eq!((c.model.as_str(), c.port), ("b", 2));
}

#[tokio::test]
async fn start_help_and_errors_and_serve() {
    assert_eq!(start(&a(&["--help"]), std::future::ready(())).await, Ok(()));
    assert!(start(&a(&["--bogus", "1"]), std::future::ready(()))
        .await
        .is_err());
    let path = model_file("start");
    let r = start(&a(&["--model", &path, "--port", "0"]), async {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await
    })
    .await;
    std::fs::remove_file(path).ok();
    assert_eq!(r, Ok(()));
}
