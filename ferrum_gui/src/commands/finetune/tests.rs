use super::*;

/// Regression (M14): the old code used `tok.bos()`, which prepended BOS even when the
/// GGUF says `add_bos_token = false`; the CLI uses `prefix_bos()`.
#[test]
fn corpus_tokens_follow_add_bos_token_like_the_cli() {
    let tk = |flag: Option<bool>| {
        let t = crate::test_support::Tiny {
            add_bos: flag,
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!(
            "ferrum_gui_bos_{}_{:?}.gguf",
            std::process::id(),
            flag
        ));
        std::fs::write(&path, t.build()).unwrap();
        let g = Gguf::open(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        GgufTokenizer::from_gguf(&g).unwrap()
    };
    let off = tk(Some(false));
    assert_eq!(off.bos(), Some(0));
    assert_eq!(corpus_tokens(&off, "hi"), off.encode("hi"));
    let on = tk(Some(true));
    assert_eq!(corpus_tokens(&on, "hi")[0], 0);
    assert_eq!(corpus_tokens(&on, "hi").len(), on.encode("hi").len() + 1);
}

#[test]
fn write_atomic_replaces_and_never_leaves_a_temp_file() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_atomic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("c.flck").to_string_lossy().into_owned();
    write_atomic(&f, b"one").unwrap();
    write_atomic(&f, b"two!").unwrap();
    assert_eq!(std::fs::read(&f).unwrap(), b"two!");
    assert!(!std::path::Path::new(&format!("{f}.tmp")).exists());
    // A directory squatting on the temp name makes the write fail; the old file survives.
    std::fs::create_dir(format!("{f}.tmp")).unwrap();
    assert!(write_atomic(&f, b"three").is_err());
    assert_eq!(std::fs::read(&f).unwrap(), b"two!");
    let _ = std::fs::remove_dir_all(&dir);
}
