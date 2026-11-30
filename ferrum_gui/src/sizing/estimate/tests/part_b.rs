use super::*;

#[test]
fn bigger_models_are_not_faster_and_epochs_scale_linearly() {
    let small = row(64, 64, 4, 2, 256, 512);
    let big = row(128, 128, 4, 4, 512, 2048);
    let h = hw(8, Some(14_000));
    assert!(
        secs(&estimate(JobKind::Train, &big, &h, None))
            > secs(&estimate(JobKind::Train, &small, &h, None))
    );
    // Char-level (no tokenizer time): doubling epochs doubles the time exactly.
    let mut one = row(32, 32, 4, 2, 64, 0);
    one.max_tokens = 0;
    one.epochs = 1;
    one.corpus_bytes = Some(100_000);
    let mut three = one.clone();
    three.epochs = 3;
    let (a, b) = (
        secs(&estimate(JobKind::Train, &one, &h, None)),
        secs(&estimate(JobKind::Train, &three, &h, None)),
    );
    assert!((b / a - 3.0).abs() < 1e-9, "{a} {b}");
    // A longer window stride means more passes over the corpus per epoch.
    let mut overlap = one.clone();
    overlap.window_stride = 1;
    assert!(secs(&estimate(JobKind::Train, &overlap, &h, None)) > 20.0 * a);
}

#[test]
fn ram_too_small_is_flagged_and_unknown_ram_is_not() {
    let mut p = row(256, 256, 8, 6, 1024, 4096);
    p.batch_size = 64;
    let small = estimate(JobKind::Train, &p, &hw(8, Some(500)), None);
    assert!(!small.fits_in_ram);
    assert!(
        small.notes.iter().any(|n| n.contains("refused")),
        "{:?}",
        small.notes
    );
    assert!(small.peak_ram_mb.unwrap() > small.ram_limit_mb.unwrap());
    let plenty = estimate(JobKind::Train, &p, &hw(8, Some(64_000)), None);
    assert!(plenty.fits_in_ram);
    let unknown = estimate(JobKind::Train, &p, &hw(8, None), None);
    assert!(unknown.fits_in_ram && unknown.ram_limit_mb.is_none());
    assert!(unknown.notes.iter().any(|n| n.contains("unknown")));
}

#[test]
fn a_faster_benchmark_shortens_the_estimate_and_a_broken_one_is_ignored() {
    let p = row(128, 128, 4, 4, 512, 2048);
    let h = hw(8, Some(14_000));
    let base = secs(&estimate(JobKind::Train, &p, &h, None));
    let same = Throughput {
        gemm_single_gflops: REF_GEMM_SINGLE_GFLOPS,
        mem_bw_gbps: REF_MEM_BW_GBPS,
    };
    assert!((secs(&estimate(JobKind::Train, &p, &h, Some(&same))) - base).abs() < 1e-9);
    let fast = Throughput {
        gemm_single_gflops: 2.0 * REF_GEMM_SINGLE_GFLOPS,
        mem_bw_gbps: REF_MEM_BW_GBPS,
    };
    let e = estimate(JobKind::Train, &p, &h, Some(&fast));
    assert!((secs(&e) / base - 0.5).abs() < 0.01);
    assert!(e.notes[0].contains("Scaled by your Capable benchmark"));
    for bad in [0.0, -1.0, f64::NAN] {
        let b = Throughput {
            gemm_single_gflops: bad,
            mem_bw_gbps: 1.0,
        };
        assert_eq!(secs(&estimate(JobKind::Train, &p, &h, Some(&b))), base);
    }
    // Absurd benchmarks are clamped to 0.25x..4x.
    let silly = Throughput {
        gemm_single_gflops: 1e9,
        mem_bw_gbps: 1e9,
    };
    assert!((secs(&estimate(JobKind::Train, &p, &h, Some(&silly))) / base - 0.25).abs() < 0.01);
}
