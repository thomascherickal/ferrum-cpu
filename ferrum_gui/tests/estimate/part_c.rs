use super::*;

#[test]
fn estimate_follows_the_live_machine() {
    // The estimate reads the real thread count and RAM, not constants.
    let hw = ferrum_gui_lib::hardware::detect();
    let d = run(
        JobKind::Download,
        JobParams {
            max_mb: 10.0,
            ..JobParams::default()
        },
    );
    assert!(d.threads_used >= 1 && d.threads_used <= hw.logical_cores);
    let avail = d.ram_available_mb.expect("RAM is known on this platform");
    assert!(avail > 0.0 && avail <= hw.ram_total_mb.unwrap() as f64);
    assert!(!d.uses_gpu);
    // The thread count follows the request, capped by the machine.
    let one = run(
        JobKind::Train,
        JobParams {
            threads: 1,
            ..tiny_train()
        },
    );
    assert_eq!(one.threads_used, 1);
}
