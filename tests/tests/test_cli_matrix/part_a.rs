use super::*;

#[test]
fn the_invocation_matcher_wants_a_subcommand_position_and_whole_names() {
    for hit in [
        "tt(&[\"eval\", m])",
        "vec![\"eval\"]",
        "Command::new(B).arg(\"eval\")",
    ] {
        assert!(invokes(hit, "eval"), "{hit}");
    }
    for miss in [
        "assert!(out.contains(\"eval\"))",
        "tt(&[\"run\", \"eval\"])",
        "tt(&[\"eval-gguf\", m])",
        "tt(&[\"evaluate\"])",
        "// eval",
    ] {
        assert!(!invokes(miss, "eval"), "{miss}");
    }
}

#[test]
fn every_subcommand_has_a_binary_test() {
    let names = subcommands();
    assert_eq!(names.len(), 13, "spec_for lists 13 subcommands: {names:?}");
    let tests = cli_tests();
    for name in &names {
        assert!(
            invokes(&tests, name),
            "no slm_cli/tests/*.rs passes \"{name}\" to the binary; add a test that runs it"
        );
    }
}

#[test]
fn every_route_has_an_http_e2e_test() {
    let paths = routes();
    assert_eq!(paths.len(), 5, "http.rs routes: {paths:?}");
    let e2e = read_tree("slm_server/tests/tiny_http_e2e", false);
    for path in &paths {
        assert!(
            e2e.contains(&format!("\"{path}\"")),
            "slm_server/tests/tiny_http_e2e.rs never requests {path}; add a test that does"
        );
    }
}
