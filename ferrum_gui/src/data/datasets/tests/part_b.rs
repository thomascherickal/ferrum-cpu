use super::*;

#[test]
fn the_curated_downloads_pick_the_source_and_check_credentials() {
    use crate::test_support::http_server;
    let d = scratch("curated");
    let dir = d.to_str().unwrap();
    let (base, rx) = http_server("200 OK", b"story".to_vec(), 3);
    let hosts = Hosts {
        hf: &base,
        kaggle: &base,
    };
    let e = download_dataset_from(&hosts, None, None, "nope", dir, &mut Progress::silent())
        .unwrap_err();
    assert_eq!(e, "unknown dataset id 'nope'");
    let hf = download_dataset_from(
        &hosts,
        None,
        Some("tok".into()),
        "tinystories-valid",
        dir,
        &mut Progress::silent(),
    )
    .unwrap();
    assert_eq!((hf.source.as_str(), hf.bytes), ("huggingface", 5));
    assert!(hf.path.ends_with("TinyStories-valid.txt"));
    let sent = rx.recv().unwrap();
    assert!(sent.contains("/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"));
    assert!(sent.to_lowercase().contains("authorization: bearer tok"));

    let e = download_dataset_from(
        &hosts,
        None,
        None,
        "shakespeare-plays",
        dir,
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(e.starts_with("Kaggle needs credentials"), "{e}");
    let creds = KaggleCreds {
        username: "u".into(),
        key: "k".into(),
    };
    let k = download_dataset_from(
        &hosts,
        Some(creds),
        None,
        "shakespeare-plays",
        dir,
        &mut Progress::silent(),
    )
    .unwrap();
    assert_eq!(k.source, "kaggle");
    let sent = rx.recv().unwrap();
    assert!(sent.contains(
        "/api/v1/datasets/download/kingburrito666/shakespeare-plays/Shakespeare_data.csv"
    ));
    std::fs::remove_dir_all(&d).unwrap();
}
