use super::*;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn thread_env_accepts_only_positive_integers() {
    use super::super::parse_thread_env as p;
    assert_eq!((p("4"), p("8")), (Some(4), Some(8)));
    for bad in ["abc", "0", "-2", "", "1.5", "4x", " 8 "] {
        assert_eq!(p(bad), None, "{bad:?}");
    }
}

#[test]
fn num_threads_is_at_least_one() {
    assert!(num_threads() >= 1);
}

#[test]
fn run_covers_every_row_exactly_once() {
    // A large output (above the threshold) split across the pool must fill
    // every element exactly once, regardless of how many workers ran it.
    let (m, n) = (257usize, 129usize);
    let out = run(m, n, move |r0, r1, block| {
        for i in r0..r1 {
            let o = (i - r0) * n;
            for j in 0..n {
                block[o + j] = (i * n + j) as f32;
            }
        }
    });
    assert_eq!(out.len(), m * n);
    for (idx, &v) in out.iter().enumerate() {
        assert_eq!(v, idx as f32, "element {idx} not written exactly once");
    }
}

#[test]
fn run_scoped_covers_every_row_exactly_once_at_any_thread_count() {
    for (m, n) in [
        (0usize, 4usize),
        (1, 3),
        (2, 5),
        (7, 3),
        (64, 1),
        (257, 129),
    ] {
        for threads in 1..=8 {
            let out = run_scoped_with(threads, m, n, |r0, r1, block| {
                assert_eq!(block.len(), (r1 - r0) * n);
                assert!(block.iter().all(|&v| v == 0.0), "block starts zeroed");
                for i in r0..r1 {
                    for j in 0..n {
                        block[(i - r0) * n + j] = (i * n + j) as f32;
                    }
                }
            });
            assert_eq!(out.len(), m * n);
            for (idx, &v) in out.iter().enumerate() {
                assert_eq!(v, idx as f32, "{m}x{n} threads={threads} element {idx}");
            }
        }
    }
    // A zero-width output must not panic in the row split.
    assert!(run_scoped_with(4, 5, 0, |_, _, _| {}).is_empty());
}

#[test]
fn prefers_scoped_switches_at_the_threshold() {
    assert!(!prefers_scoped(SCOPED_MIN_COST - 1));
    assert!(prefers_scoped(SCOPED_MIN_COST));
}

#[test]
fn should_parallelize_gates_on_size() {
    assert!(
        !should_parallelize(1, usize::MAX),
        "single row stays serial"
    );
    assert!(!should_parallelize(1000, 0), "trivial work stays serial");
    assert_eq!(
        should_parallelize(1000, PARALLEL_THRESHOLD),
        num_threads() > 1
    );
}

#[test]
fn run_1d_covers_every_column_exactly_once() {
    let total = 1000usize;
    let out = run_1d(total, 64, move |j0, j1, block| {
        for (idx, j) in (j0..j1).enumerate() {
            block[idx] = (j * 2) as f32;
        }
    });
    assert_eq!(out.len(), total);
    for (j, &v) in out.iter().enumerate() {
        assert_eq!(v, (j * 2) as f32, "column {j} not written exactly once");
    }
}
