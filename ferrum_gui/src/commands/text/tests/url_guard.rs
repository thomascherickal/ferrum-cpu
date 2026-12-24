use super::*;

#[test]
fn check_public_url_rejects_local_and_private_targets() {
    for bad in [
        "http://localhost/secret",
        "https://LOCALHOST.:8080/x",
        "http://sub.localhost/x",
        "http://127.0.0.1/x",
        "http://127.1.2.3:9000/x",
        "http://[::1]/x",
        "http://[::1]:8080/x",
        "http://0.0.0.0/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/x",
        "http://192.168.1.1/x",
        "http://172.16.0.1/x",
        "http://172.31.255.255/x",
        "http://[::ffff:127.0.0.1]/x",
        "http://user@127.0.0.1/x",
        "ftp://example.com/x",
    ] {
        assert!(check_public_url(bad).is_err(), "expected error for {bad}");
    }
    for ok in [
        "https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "http://example.com:8080/a.txt",
        "https://8.8.8.8/x",
        "https://172.15.0.1/x",
        "https://172.32.0.1/x",
    ] {
        assert!(check_public_url(ok).is_ok(), "expected ok for {ok}");
    }
}
