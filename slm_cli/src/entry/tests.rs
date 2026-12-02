use super::is_closed_stdout;

#[test]
fn closed_stdout_messages_by_platform() {
    for (msg, want) in [
        ("failed printing to stdout: Broken pipe (os error 32)", true),
        (
            "failed printing to stdout: The pipe is being closed. (os error 232)",
            true,
        ),
        (
            "failed printing to stdout: The pipe has been ended. (os error 109)",
            true,
        ),
        (
            "failed printing to stdout: No process is on the other end of the pipe. (os error 233)",
            true,
        ),
        (
            "failed printing to stdout: No space left on device (os error 28)",
            false,
        ),
        ("Broken pipe", false),
        ("", false),
    ] {
        assert_eq!(is_closed_stdout(msg), want, "{msg}");
    }
}

#[test]
fn test_stdout_panic_hook_delegates() {
    use super::stdout_panic_hook;
    let prev = std::panic::take_hook();
    let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let c = called.clone();
    std::panic::set_hook(Box::new(move |info| {
        stdout_panic_hook(info, &|_| {
            c.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    }));
    let _ = std::panic::catch_unwind(|| {
        panic!("testing stdout panic hook");
    });
    std::panic::set_hook(prev);
    assert!(called.load(std::sync::atomic::Ordering::SeqCst));
}
