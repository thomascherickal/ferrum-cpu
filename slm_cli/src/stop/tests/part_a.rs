use super::*;

#[test]
fn max_seconds_accepts_fractions_and_rejects_nonsense() {
    assert_eq!(max_seconds(&args(&[])), Ok(None));
    assert_eq!(
        max_seconds(&args(&["--max-seconds", "0.25"])),
        Ok(Some(Duration::from_millis(250)))
    );
    for bad in ["0", "-1", "nan", "inf", "1e30"] {
        let e = max_seconds(&args(&["--max-seconds", bad])).unwrap_err();
        assert!(e.contains("--max-seconds"), "{bad}: {e}");
    }
}

#[test]
fn condition_watches_the_stop_file_next_to_the_output() {
    let c = condition(&args(&[]), "out/model.gguf").unwrap();
    assert_eq!(c.stop_file().unwrap().to_str(), Some("out/model.gguf.stop"));
    assert_eq!(c.should_stop(), None);
    let t = condition(&args(&["--max-seconds", "3600"]), "m").unwrap();
    assert_eq!(t.should_stop(), None);
}

#[test]
fn the_stop_report_names_the_checkpoint_or_says_there_is_none() {
    assert_eq!(
        announcement(StopCause::StopFile, 7, Some("m.ckpt")),
        "stopped early at step 7: stop file found; resume with --resume m.ckpt"
    );
    let none = announcement(StopCause::TimeBudget, 3, None);
    assert!(none.starts_with("stopped early at step 3: time budget reached; no checkpoint"));
    assert!(none.ends_with("(pass --checkpoint to make a stopped run resumable)"));
    assert_eq!(
        announcement(StopCause::Cancelled, 5, Some("m.ckpt")),
        "interrupted at step 5: checkpoint written to m.ckpt; resume with --resume m.ckpt"
    );
    let none = announcement(StopCause::Cancelled, 2, None);
    assert!(
        none.starts_with("interrupted at step 2: no checkpoint was configured; nothing saved"),
        "{none}"
    );
}

#[test]
fn the_interrupt_flag_is_one_more_source_and_wins_a_tie() {
    let dir = std::env::temp_dir().join(format!("ferrum_cli_stop_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let anchor = dir.join("m.gguf").to_str().unwrap().to_string();
    let flag = Arc::new(AtomicBool::new(false));
    let c = condition_with(
        &args(&["--max-seconds", "3600"]),
        &anchor,
        Some(flag.clone()),
    )
    .unwrap();
    assert_eq!(c.should_stop(), None);
    flag.store(true, Ordering::Relaxed);
    assert_eq!(c.should_stop(), Some(StopCause::Cancelled));
    // With every source firing at once the fixed order decides: flag, file, deadline.
    std::fs::write(format!("{anchor}.stop"), b"").unwrap();
    let all = condition_with(
        &args(&["--max-seconds", "1e-9"]),
        &anchor,
        Some(flag.clone()),
    )
    .unwrap();
    assert_eq!(all.should_stop(), Some(StopCause::Cancelled));
    flag.store(false, Ordering::Relaxed);
    assert_eq!(all.should_stop(), Some(StopCause::StopFile));
    all.clear_stop_file();
    assert_eq!(all.should_stop(), Some(StopCause::TimeBudget));
    // Without a flag (no handler installed) only the file and the deadline count.
    let plain = condition_with(&args(&[]), &anchor, None).unwrap();
    assert_eq!(plain.should_stop(), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn report_is_silent_for_a_finished_run_and_consumes_the_stop_file() {
    let dir = std::env::temp_dir().join(format!("ferrum_cli_report_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let anchor = dir.join("m.gguf").to_str().unwrap().to_string();
    let c = condition(&args(&[]), &anchor).unwrap();
    std::fs::write(format!("{anchor}.stop"), b"").unwrap();
    assert_eq!(report(&c, None, Some("m.ckpt")), None);
    assert!(
        c.stop_file().unwrap().exists(),
        "a finished run leaves the file alone"
    );
    let got = report(&c, Some((StopCause::StopFile, 4)), Some("m.ckpt"));
    assert_eq!(got, Some(StopCause::StopFile));
    assert!(!c.stop_file().unwrap().exists());
    let _ = std::fs::remove_dir_all(&dir);
}
