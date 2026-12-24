use super::*;

#[test]
fn sanitize_log_path_strips_control_chars_and_caps_length() {
    assert_eq!(
        sanitize_log_path("/v1/info\r\nFAKE /admin -> 200\x1b[31m\0\t"),
        "/v1/infoFAKE /admin -> 200[31m"
    );
    let long = "/".to_string() + &"a".repeat(200);
    assert_eq!(sanitize_log_path(&long).len(), 120);
}

#[test]
fn check_loopback_guard_refuses_non_loopback_resolved_address() {
    let mut c = cfg("m.gguf".into(), None);
    c.host = "localhost".into();
    let e = check_loopback_guard(&c, false, "address 192.168.1.5:8080").unwrap_err();
    assert!(
        e.contains("refusing to listen on non-loopback address 192.168.1.5:8080"),
        "{e}"
    );
    assert!(check_loopback_guard(&c, true, "address 127.0.0.1:8080").is_ok());
    c.token = Some("tok".into());
    assert!(check_loopback_guard(&c, false, "address 192.168.1.5:8080").is_ok());
    c.token = None;
    c.allow_unauthenticated = true;
    assert!(check_loopback_guard(&c, false, "address 192.168.1.5:8080").is_ok());
}
