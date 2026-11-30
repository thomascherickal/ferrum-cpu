use super::*;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_ds_mod_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn download_commands_refuse_bad_destination_folders() {
    use tauri::async_runtime::block_on;
    let app = tauri::test::mock_app();
    let h = app.handle();
    for bad in ["/dev/shm/x", "/proc/x", "", "a\0b"] {
        let d = bad.to_string();
        let e = block_on(download_dataset(h.clone(), "any".into(), d.clone())).unwrap_err();
        assert!(e.contains("download folder"), "{bad:?}: {e}");
        let e = block_on(download_hf_file(
            h.clone(),
            "o/n".into(),
            "f".into(),
            None,
            d.clone(),
            None,
        ))
        .unwrap_err();
        assert!(e.contains("download folder"), "{bad:?}: {e}");
        let e = block_on(download_kaggle_file(h.clone(), "o/n".into(), "f".into(), d)).unwrap_err();
        assert!(e.contains("download folder"), "{bad:?}: {e}");
    }
}

#[test]
fn catalog_is_nonempty_and_cpu_sized() {
    let c = catalog();
    assert!(!c.is_empty());
    for d in &c {
        assert!(d.approx_mb <= CPU_MAX_MB, "{} exceeds CPU budget", d.id);
        assert!(
            d.source == "huggingface" || d.source == "kaggle",
            "bad source for {}",
            d.id
        );
        assert!(!d.repo.is_empty() && !d.file.is_empty());
    }
    let mut ids: Vec<&str> = c.iter().map(|d| d.id.as_str()).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n, "duplicate dataset ids");
    assert!(cpu_catalog().iter().all(|d| d.approx_mb <= CPU_MAX_MB));
    assert_eq!(cpu_catalog(), list_datasets());
}

#[test]
fn the_curated_and_generic_downloads_pick_the_source_and_check_credentials() {
    use crate::test_support::http_server;
    let d = scratch("curated_generic");
    let dir = d.to_str().unwrap();
    let (base, rx) = http_server("200 OK", b"story".to_vec(), 6);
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
        Some(creds.clone()),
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
