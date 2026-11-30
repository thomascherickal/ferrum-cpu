use super::*;

#[test]
fn run_1d_serial_when_min_chunk_exceeds_total() {
    // min_chunk ≥ total collapses to a single serial invocation.
    let out = run_1d(50, 1_000_000, move |j0, j1, block| {
        for (idx, j) in (j0..j1).enumerate() {
            block[idx] = j as f32;
        }
    });
    assert_eq!(out.len(), 50);
    assert!(out.iter().enumerate().all(|(j, &v)| v == j as f32));
}

#[test]
fn should_parallelize_1d_gates() {
    assert!(
        !should_parallelize_1d(1, usize::MAX),
        "single element stays serial"
    );
    assert!(!should_parallelize_1d(1000, 0), "no work stays serial");
    assert_eq!(
        should_parallelize_1d(PARALLEL_THRESHOLD, 1),
        num_threads() > 1
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn build_pool_degrades_when_spawn_fails() {
    let ok = |_: usize, _: std::sync::mpsc::Receiver<Job>| Ok(());
    assert_eq!(build_pool(4, ok).senders.len(), 4);
    let flaky = |id: usize, _: std::sync::mpsc::Receiver<Job>| {
        if id < 2 {
            Ok(())
        } else {
            Err(std::io::Error::other("EAGAIN"))
        }
    };
    assert_eq!(build_pool(4, flaky).senders.len(), 2);
    let none = |_: usize, _: std::sync::mpsc::Receiver<Job>| Err(std::io::Error::other("x"));
    assert!(build_pool(4, none).senders.is_empty());
}

/// Regression: a panicking kernel used to kill its pool worker for good, so
/// every later parallel call on that worker failed with "worker thread
/// disconnected" (a long-lived server then errored on every request).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn worker_panic_fails_that_call_but_not_the_pool() {
    let boom = |f: &dyn Fn() -> Vec<f32>| {
        let r = catch_unwind(AssertUnwindSafe(f));
        let msg = r.unwrap_err();
        msg.downcast_ref::<String>().cloned()
    };
    // Enough rounds that every worker has run (and survived) a panicking job.
    for _ in 0..(2 * num_threads() + 2) {
        let m = boom(&|| run(512, 4, |_, _, _| panic!("kernel boom")));
        let m1 = boom(&|| run_1d(4096, 1, |_, _, _| panic!("kernel boom")));
        // Serial (one thread) the panic is the kernel's own; pooled it is the pool's report.
        let want = ["kernel boom", WORKER_PANICKED][(num_threads() > 1) as usize];
        assert!(m.unwrap().contains(want));
        assert!(m1.unwrap().contains(want));
    }
    let out = run(257, 3, |r0, r1, b| {
        for i in r0..r1 {
            b[(i - r0) * 3..(i - r0) * 3 + 3].fill(i as f32);
        }
    });
    assert!((0..257).all(|i| out[i * 3..i * 3 + 3].iter().all(|&v| v == i as f32)));
    let out = run_1d(1000, 1, |j0, j1, b| {
        for (k, j) in (j0..j1).enumerate() {
            b[k] = j as f32;
        }
    });
    assert!(out.iter().enumerate().all(|(j, &v)| v == j as f32));
}
