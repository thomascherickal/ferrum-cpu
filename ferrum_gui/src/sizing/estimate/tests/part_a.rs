use super::*;

#[test]
fn interp_is_linear_and_clamped() {
    let pts = [(1.0, 10.0), (3.0, 30.0)];
    assert_eq!(interp(&pts, 0.0), 10.0);
    assert_eq!(interp(&pts, 2.0), 20.0);
    assert_eq!(interp(&pts, 9.0), 30.0);
    assert!((interp_log(&[(1.0, 0.0), (100.0, 2.0)], 10.0) - 1.0).abs() < 1e-9);
}

#[test]
fn bytes_per_token_grows_with_vocabulary_and_matches_the_measurements() {
    let mut last = 0.0;
    for v in [0, 256, 300, 512, 1024, 2048, 4096, 50_000] {
        let b = bytes_per_token(v);
        assert!(b >= last, "{v}: {b} < {last}");
        last = b;
    }
    assert_eq!(bytes_per_token(1024), 2.332);
}

#[test]
fn training_speed_reproduces_manual_6_7_within_35_percent() {
    // (params row, Manual tokens/s at 8 threads on the reference machine)
    let rows = [
        (row(64, 64, 4, 2, 256, 512), 16_113.0),
        (row(128, 128, 4, 4, 512, 2048), 3_202.0),
        (row(256, 256, 8, 6, 1024, 4096), 652.0),
        (row(256, 384, 8, 8, 1536, 8192), 268.0),
    ];
    for (p, manual) in rows {
        let e = estimate(JobKind::Train, &p, &hw(8, Some(14_000)), None);
        let rate = 1_000_000.0 / secs(&e);
        let ratio = rate / manual;
        assert!(
            (0.65..1.35).contains(&ratio),
            "{} tokens/s vs Manual {manual}",
            rate
        );
    }
}

#[test]
fn training_ram_is_in_the_range_of_the_measured_peaks() {
    // Manual §6.7 peak RSS. It includes ~130 MB of process, corpus and tokenizer-training
    // memory the estimate (the app's own guard) does not count, so the smallest run is
    // under-estimated and the larger ones are ~1.5x conservative.
    let rows = [
        (row(64, 64, 4, 2, 256, 512), 176.0),
        (row(128, 128, 4, 4, 512, 2048), 297.0),
        (row(256, 256, 8, 6, 1024, 4096), 1400.0),
        (row(256, 384, 8, 8, 1536, 8192), 3000.0),
    ];
    let mut got = vec![];
    for (mut p, measured_mb) in rows {
        p.corpus_bytes = Some(8_000_000);
        let e = estimate(JobKind::Train, &p, &hw(8, Some(14_000)), None);
        got.push((e.peak_ram_mb.unwrap(), measured_mb));
    }
    for (est, measured) in &got {
        assert!((0.25..1.8).contains(&(est / measured)), "{got:?}");
    }
}

#[test]
fn more_cores_are_never_slower_and_beyond_eight_is_flat() {
    let p = row(128, 128, 4, 4, 512, 2048);
    let times: Vec<f64> = [1, 2, 3, 4, 6, 8, 16, 64]
        .iter()
        .map(|&t| secs(&estimate(JobKind::Train, &p, &hw(t, Some(14_000)), None)))
        .collect();
    assert!(times.windows(2).all(|w| w[1] <= w[0] + 1e-9), "{times:?}");
    assert!(
        times[0] > times[5] * 2.0,
        "1 thread should be >2x slower than 8"
    );
    assert_eq!(times[5], times[7], "flat beyond 8");
    // A request for more threads than the machine has does not help.
    let mut greedy = p.clone();
    greedy.threads = 64;
    assert_eq!(
        secs(&estimate(JobKind::Train, &greedy, &hw(4, Some(9000)), None)),
        times[3]
    );
}
