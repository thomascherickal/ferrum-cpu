use super::*;

#[test]
fn mutated_files_and_states_never_panic_or_exhaust_memory() {
    if std::env::var_os(CHILD_ENV).is_some() {
        fuzz_child();
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let log = std::env::temp_dir().join(format!("ferrum_fuzz_{}.log", std::process::id()));
    // On Linux `ulimit -v` caps the child's address space (KiB); glibc arenas stay small with one
    // thread. Other platforms have no usable `ulimit -v` (macOS refuses it, Windows has no sh),
    // so there the child runs uncapped and only the panic/crash check applies.
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = std::process::Command::new("sh");
        c.args([
            "-c",
            "ulimit -v 1048576; exec \"$0\" --exact mutated_files_and_states_never_panic_or_exhaust_memory --test-threads 1 --nocapture",
        ]);
        c
    };
    #[cfg(not(target_os = "linux"))]
    let mut cmd = {
        let mut c = std::process::Command::new(&exe);
        c.args([
            "--exact",
            "mutated_files_and_states_never_panic_or_exhaust_memory",
            "--test-threads",
            "1",
            "--nocapture",
        ]);
        c
    };
    #[cfg(target_os = "linux")]
    cmd.arg(&exe);
    let out = cmd
        .env(CHILD_ENV, "1")
        .env("FERRUM_FUZZ_LOG", &log)
        .env("MALLOC_ARENA_MAX", "1")
        .output()
        .expect("spawn fuzz child");
    let last = std::fs::read_to_string(&log).unwrap_or_default()
        + " stage "
        + &std::fs::read_to_string(format!("{}.stage", log.display())).unwrap_or_default();
    let _ = std::fs::remove_file(format!("{}.stage", log.display()));
    let _ = std::fs::remove_file(&log);
    // Keep the offending input next to the log for reproduction when set.
    if !out.status.success() {
        if let Some(keep) = std::env::var_os("FERRUM_FUZZ_KEEP") {
            let _ = std::fs::copy(format!("{}.bin", log.display()), keep);
        }
    }
    let _ = std::fs::remove_file(format!("{}.bin", log.display()));
    assert!(
        out.status.success(),
        "fuzz child failed ({:?}); last case: {last}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(25)
            .collect::<Vec<_>>()
            .join("\n")
    );
}
