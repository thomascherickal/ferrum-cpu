use super::*;

#[test]
fn hf_and_kaggle_urls_are_well_formed() {
    assert_eq!(
        hf_resolve_url(
            HOSTS.hf,
            "roneneldan/TinyStories",
            "TinyStories-valid.txt",
            "main"
        )
        .unwrap(),
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
    );
    assert!(hf_resolve_url(HOSTS.hf, "a/b", "f.txt", "")
        .unwrap()
        .ends_with("/resolve/main/f.txt"));
    assert_eq!(
        kaggle_file_url(
            HOSTS.kaggle,
            "kingburrito666/shakespeare-plays",
            "Shakespeare_data.csv"
        )
        .unwrap(),
        "https://www.kaggle.com/api/v1/datasets/download/kingburrito666/shakespeare-plays/Shakespeare_data.csv"
    );
}

#[test]
fn safe_basename_and_dest_path_strip_traversal() {
    assert_eq!(
        safe_basename("wikitext-2-raw/wiki.train.raw", "fb"),
        "wiki.train.raw"
    );
    assert_eq!(safe_basename("a/b/c.txt", "fb"), "c.txt");
    assert_eq!(safe_basename("../../etc/passwd", "fb"), "passwd");
    assert_eq!(safe_basename("", "fallback"), "fallback");
    assert_eq!(safe_basename("..", "fallback"), "fallback");
    assert_eq!(
        dest_path("/tmp/out", "sub/dir/file.txt", "fb"),
        Path::new("/tmp/out/file.txt")
    );
}

#[test]
fn download_rejects_non_http_urls_before_network() {
    let dest = std::env::temp_dir().join("ferrum_ds_test_noop.bin");
    let err = download_to_file(
        "ftp://example.com/x",
        None,
        None,
        &dest,
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(err.contains("http://"));
}

#[test]
fn stream_complete_over_cap_and_midway_errors_behave_atomically() {
    let d = scratch("stream");
    let dest = d.join("f.txt");
    assert_eq!(
        stream_to_dest(&b"hello"[..], &dest, 10, None, &mut Progress::silent()).unwrap(),
        5
    );
    assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    assert!(!d.join("f.txt.part").exists());
    assert_eq!(
        stream_to_dest(&b"0123456789"[..], &dest, 10, None, &mut Progress::silent()).unwrap(),
        10
    );

    let err_cap = stream_to_dest(
        &b"0123456789A"[..],
        &dest,
        10,
        None,
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(err_cap.contains("exceeds the 10 byte limit"), "{err_cap}");
    assert_eq!(std::fs::read(&dest).unwrap(), b"0123456789");

    std::fs::write(&dest, b"old").unwrap();
    assert!(stream_to_dest(
        FailingReader(100),
        &dest,
        1000,
        None,
        &mut Progress::silent()
    )
    .is_err());
    assert!(stream_to_dest(&b""[..], &dest, 10, None, &mut Progress::silent()).is_err());
    assert_eq!(std::fs::read(&dest).unwrap(), b"old");
    assert!(!d.join("f.txt.part").exists());
    std::fs::remove_dir_all(&d).unwrap();
}
