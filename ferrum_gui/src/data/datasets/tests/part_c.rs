use super::*;

#[test]
fn the_generic_downloads_check_their_ids_and_credentials() {
    use crate::test_support::http_server;
    let d = scratch("generic");
    let dir = d.to_str().unwrap();
    let (base, rx) = http_server("200 OK", b"story".to_vec(), 4);
    let hosts = Hosts {
        hf: &base,
        kaggle: &base,
    };
    let creds = KaggleCreds {
        username: "u".into(),
        key: "k".into(),
    };
    let e = download_hf_from(
        &hosts,
        None,
        (" ", "f", None, dir, None),
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(e.contains("provide a HuggingFace repo"), "{e}");
    let hf2 = download_hf_from(
        &hosts,
        Some("env".into()),
        ("o/n", "sub/f.txt", Some("v2"), dir, Some("mine".into())),
        &mut Progress::silent(),
    )
    .unwrap();
    assert_eq!((hf2.source.as_str(), hf2.bytes), ("huggingface", 5));
    assert!(hf2.path.ends_with("f.txt"));
    let sent = rx.recv().unwrap();
    assert!(sent.contains("/datasets/o/n/resolve/v2/sub/f.txt"));
    assert!(sent.to_lowercase().contains("bearer mine"));

    download_hf_from(
        &hosts,
        Some("env".into()),
        ("o/n", "f.txt", None, dir, None),
        &mut Progress::silent(),
    )
    .unwrap();
    assert!(rx.recv().unwrap().to_lowercase().contains("bearer env"));

    let e = download_kaggle_from(&hosts, None, "", "f", dir, &mut Progress::silent()).unwrap_err();
    assert!(e.contains("provide a Kaggle owner/slug"), "{e}");
    let e = download_kaggle_from(&hosts, None, "o/n", "f.csv", dir, &mut Progress::silent())
        .unwrap_err();
    assert!(e.starts_with("Kaggle needs credentials"), "{e}");
    let k2 = download_kaggle_from(
        &hosts,
        Some(creds),
        "o/n",
        "f.csv",
        dir,
        &mut Progress::silent(),
    )
    .unwrap();
    assert_eq!((k2.source.as_str(), k2.bytes), ("kaggle", 5));
    assert!(rx
        .recv()
        .unwrap()
        .contains("/api/v1/datasets/download/o/n/f.csv"));
    std::fs::remove_dir_all(&d).unwrap();
}
