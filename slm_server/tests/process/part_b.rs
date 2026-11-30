use super::*;

#[test]
fn token_flag_wins_over_the_environment() {
    let model = model_file("tok-flag");
    let (mut child, _err, addr) = spawn_env(
        &model,
        &["--token", "from-flag"],
        &[("FERRUM_TOKEN", "from-env")],
    );
    check_token_gate(&addr, "from-flag");
    assert_eq!(
        http_with(
            &addr,
            "GET",
            "/v1/info",
            "",
            &[("authorization", "Bearer from-env")]
        )
        .0,
        401
    );
    child.kill().ok();
    child.wait().ok();
    std::fs::remove_file(model).ok();
}

#[test]
fn loopback_without_a_token_is_open_and_says_so() {
    let model = model_file("tok-off");
    let (mut child, mut err, addr) = spawn(&model, &[]);
    assert!(next_line(&mut err).contains("auth OFF (loopback only)"));
    assert_eq!(http(&addr, "GET", "/v1/info", "").0, 200);
    child.kill().ok();
    child.wait().ok();
    std::fs::remove_file(model).ok();
}

#[test]
fn non_loopback_host_without_a_token_is_refused_at_startup() {
    let model = model_file("tok-refuse");
    let m = model.to_str().unwrap();
    for host in ["0.0.0.0", "::", "192.0.2.1"] {
        let o = run(&["--model", m, "--host", host, "--port", "0"]);
        assert_eq!(o.status.code(), Some(1), "{host}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            err.starts_with("error: refusing to listen on non-loopback host")
                && err.contains("FERRUM_TOKEN")
                && err.contains("--allow-unauthenticated"),
            "{host}: {err}"
        );
    }
    // A token (from the environment) or the explicit opt-out lets it start.
    let (mut child, mut err, _addr) =
        spawn_env(&model, &["--host", "0.0.0.0"], &[("FERRUM_TOKEN", "t")]);
    assert!(next_line(&mut err).contains("auth ON"));
    child.kill().ok();
    child.wait().ok();
    let (mut child, mut err, addr) =
        spawn(&model, &["--host", "0.0.0.0", "--allow-unauthenticated"]);
    assert!(next_line(&mut err).contains("auth OFF (--allow-unauthenticated"));
    let port = addr.rsplit(':').next().unwrap();
    assert_eq!(
        http(&format!("127.0.0.1:{port}"), "GET", "/v1/info", "").0,
        200
    );
    child.kill().ok();
    child.wait().ok();
    std::fs::remove_file(model).ok();
}

#[test]
fn empty_token_flag_is_a_usage_error() {
    let o = run(&["--model", "m", "--token", ""]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--token must not be empty"));
}
