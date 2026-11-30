use super::*;

#[test]
fn fetch_text_reports_progress_and_a_final_event_only_on_success() {
    use crate::test_support::http_server;
    let run = |body: &[u8], cap: usize| {
        let (url, _rx) = http_server("200 OK", body.to_vec(), 1);
        let mut seen = Vec::new();
        let r = fetch_text(
            &url,
            cap,
            &mut Progress::new(Throttle::new(|| 0), |b, t| seen.push((b, t))),
        );
        (r, seen)
    };
    // The total is the announced Content-Length; the last event is the final count.
    let (r, seen) = run(b"hello world", 1024);
    assert_eq!(r.unwrap(), "hello world");
    assert_eq!(seen.first().unwrap().1, Some(11), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), (11, Some(11)), "{seen:?}");
    assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0), "{seen:?}");
    // A cap below the size: the total is the cap, so the bar can reach 100 %.
    let (r, seen) = run(b"0123456789", 4);
    assert_eq!(r.unwrap(), "0123");
    assert_eq!(seen.first().unwrap().1, Some(4), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), (4, Some(4)), "{seen:?}");
    // An empty body fails and sends no final event.
    let (r, seen) = run(b"", 1024);
    assert!(r.is_err());
    assert!(seen.iter().all(|&(b, _)| b == 0), "{seen:?}");
}

#[test]
fn save_corpus_reports_a_folder_or_file_it_cannot_make() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_savefail_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let blocker = dir.join("file");
    std::fs::write(&blocker, "x").unwrap();
    // A parent that is a regular file cannot become a folder.
    let e = save_corpus(
        "x".into(),
        blocker.join("sub/out.txt").to_str().unwrap().into(),
    )
    .unwrap_err();
    assert!(
        e.contains("cannot create") || e.contains("cannot access"),
        "{e}"
    );
    // A read-only folder refuses the file itself.
    #[cfg(unix)]
    {
        let ro = dir.join("ro");
        std::fs::create_dir(&ro).unwrap();
        let _restore = crate::test_support::restrict(&ro, 0o500, 0o700);
        let p = ro.join("out.txt").to_str().unwrap().into();
        assert!(
            _restore.is_none()
                || save_corpus("x".into(), p)
                    .unwrap_err()
                    .contains("cannot write")
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_commands_refuse_bad_paths() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_cmdpaths_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_str().unwrap().to_string();

    // read_text_file: device, directory, missing, NUL; a normal file works.
    for bad in [
        "/dev/zero",
        "/proc/self/mem",
        d.as_str(),
        "/nonexistent/x.txt",
        "a\0b",
        "",
    ] {
        assert!(read_text_file(bad.into(), None).is_err(), "{bad:?}");
    }
    let f = dir.join("ok.txt");
    std::fs::write(&f, "hello").unwrap();
    assert_eq!(
        read_text_file(f.to_str().unwrap().into(), None).unwrap(),
        "hello"
    );

    // save_corpus: refuses devices and directories, writes a new file (making parents).
    assert!(save_corpus("x".into(), "/dev/null".into()).is_err());
    assert!(save_corpus("x".into(), d.clone()).is_err());
    assert!(save_corpus("x".into(), String::new()).is_err());
    let out = dir.join("sub/out.txt");
    assert_eq!(
        save_corpus("abc".into(), out.to_str().unwrap().into()).unwrap(),
        3
    );
}
