use super::*;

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
