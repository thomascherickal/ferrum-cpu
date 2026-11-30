use super::*;

#[test]
fn read_text_file_caps_the_read_and_refuses_endless_files() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_read_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("t.txt");
    std::fs::write(&f, "héllo wörld, this is text").unwrap();
    let p = f.to_str().unwrap().to_string();
    assert_eq!(
        read_text_file(p.clone(), None).unwrap(),
        "héllo wörld, this is text"
    );
    assert_eq!(read_text_file(p.clone(), Some(5)).unwrap(), "héll");
    // A cap that splits a multi-byte char decodes lossily instead of failing.
    assert_eq!(read_text_file(p.clone(), Some(2)).unwrap(), "h\u{fffd}");
    assert_eq!(read_text_file(p.clone(), Some(0)).unwrap(), "");
    assert_eq!(
        read_text_file(p.clone(), Some(usize::MAX)).unwrap().len(),
        27
    );
    let e = read_text_file(dir.join("nope").to_str().unwrap().into(), None).unwrap_err();
    assert!(e.contains("does not exist"), "{e}");
    #[cfg(unix)]
    {
        // Regression: std::fs::read on /dev/zero never returns (and eats all RAM);
        // now refused up front by the path check.
        let e = read_text_file("/dev/zero".into(), Some(1000)).unwrap_err();
        assert!(e.contains("not allowed"), "{e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fetch_text_rejects_non_http_urls() {
    // Validation happens before any network access, so these never hit the
    // wire — they fail fast with a clear message.
    for url in [
        "ftp://example.com/x",
        "file:///etc/passwd",
        "javascript:1",
        "",
    ] {
        let err = fetch_text(url, 1024, &mut Progress::silent()).unwrap_err();
        assert!(
            err.contains("http://"),
            "unexpected error for {url:?}: {err}"
        );
    }
}

#[test]
fn fetch_text_returns_the_body_up_to_the_cap_and_refuses_failures() {
    use crate::test_support::http_server;
    let (url, _rx) = http_server("200 OK", "héllo wörld".as_bytes().to_vec(), 1);
    assert_eq!(
        fetch_text(&url, 1024, &mut Progress::silent()).unwrap(),
        "héllo wörld"
    );
    // The cap cuts the body (lossily when it splits a character); a cap of 0 still reads a byte.
    let (url, _rx) = http_server("200 OK", "héllo".as_bytes().to_vec(), 2);
    assert_eq!(
        fetch_text(&url, 2, &mut Progress::silent()).unwrap(),
        "h\u{fffd}"
    );
    assert_eq!(fetch_text(&url, 0, &mut Progress::silent()).unwrap(), "h");
    let (url, _rx) = http_server("200 OK", Vec::new(), 1);
    assert_eq!(
        fetch_text(&url, 8, &mut Progress::silent()).unwrap_err(),
        "downloaded resource was empty"
    );
    let (url, _rx) = http_server("404 Not Found", b"no".to_vec(), 1);
    assert!(fetch_text(&url, 8, &mut Progress::silent())
        .unwrap_err()
        .starts_with("download failed:"));
    // The command itself (8 MiB default, events) is driven through IPC in `ipc_tests.rs`.
}
