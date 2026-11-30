use super::*;

#[test]
fn repeated_flags_keep_all_values() {
    let a = Args::parse(&s(&["--stop", "a", "--stop", "b"]), SPEC).unwrap();
    assert_eq!(a.get_all("stop"), vec!["a", "b"]);
    assert_eq!(a.value("stop"), Some("b"));
}

#[test]
fn repeated_scalar_flag_last_wins() {
    let a = Args::parse(&s(&["--n", "1", "--n", "2"]), SPEC).unwrap();
    assert_eq!(a.get("n", 0usize), 2);
}

#[test]
fn negative_number_is_a_value() {
    let a = Args::parse(&s(&["--temp", "-1"]), SPEC).unwrap();
    assert_eq!(a.get("temp", 0.0f32), -1.0);
}

#[test]
fn bool_and_positionals_mix() {
    let a = Args::parse(&s(&["m.gguf", "--stream", "hello", "-v"]), SPEC).unwrap();
    assert!(a.has("stream") && a.verbose);
    assert_eq!(a.positional, vec!["m.gguf", "hello"]);
}

#[test]
fn bool_does_not_consume_next_argument() {
    let a = Args::parse(&s(&["--stream", "7"]), SPEC).unwrap();
    assert!(a.has("stream"));
    assert_eq!(a.positional, vec!["7"]);
    assert!(a.value("stream").is_none());
}

#[test]
fn long_verbose_and_absent_flags() {
    let a = Args::parse(&s(&["--verbose"]), SPEC).unwrap();
    assert!(a.verbose);
    let a = Args::parse(&s(&[]), SPEC).unwrap();
    assert!(!a.verbose && !a.has("stream") && a.positional.is_empty());
    assert_eq!(a.get("n", 9usize), 9);
    assert!(a.get_all("stop").is_empty());
    assert_eq!(a.value("n"), None);
}

#[test]
fn single_dash_is_positional() {
    let a = Args::parse(&s(&["-x", "-"]), SPEC).unwrap();
    assert_eq!(a.positional, vec!["-x", "-"]);
}

#[test]
fn unknown_flag_lists_valid_ones() {
    let e = err(&["--nope"]);
    assert!(e.contains("unknown flag --nope"), "{e}");
    assert!(e.contains("--stop") && e.contains("--temp"), "{e}");
    assert!(!e.contains(" for '"), "{e}");
}

#[test]
fn unknown_flag_names_the_command() {
    let e = Args::parse_for("info", &s(&["--epochs", "3"]), NO_FLAGS)
        .err()
        .unwrap();
    assert!(e.contains("unknown flag --epochs for 'info'"), "{e}");
}

#[test]
fn bare_double_dash_is_unknown() {
    assert!(err(&["--"]).contains("unknown flag --"));
}

#[test]
fn missing_value_at_end_is_an_error() {
    assert_eq!(err(&["--temp"]), "--temp needs a value");
    assert_eq!(err(&["--name"]), "--name needs a value");
    assert_eq!(err(&["--stop"]), "--stop needs a value");
}

#[test]
fn each_kind_rejects_unparsable_values() {
    for (flag, bad, what) in [
        ("n", "12x", "a non-negative integer"),
        ("n", "-3", "a non-negative integer"),
        ("seed", "1.5", "a non-negative integer"),
        ("temp", "hot", "a number"),
        ("budget", "5e", "a number"),
    ] {
        let e = err(&[&format!("--{flag}"), bad]);
        assert_eq!(e, format!("--{flag}: cannot parse '{bad}' as {what}"));
    }
}
