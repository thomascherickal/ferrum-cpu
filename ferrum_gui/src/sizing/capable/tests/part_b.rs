use super::*;

#[test]
fn bytes_per_sec_handles_degenerate_clocks() {
    assert_eq!(bytes_per_sec(1000, 0.5), 2000.0);
    for secs in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(bytes_per_sec(1000, secs), 0.0, "{secs}");
    }
}

#[test]
fn gemm_throughput_is_positive_and_sane() {
    let g = measure_gemm_gflops();
    // The lower bound is only "a real, finite measurement": CI measures
    // coverage with instrumented code beside other tests, and a tighter floor
    // (0.1) failed there at 0.07 and 0.09 GFLOP/s.
    assert!(
        g.is_finite() && g > 0.0 && g < 5000.0,
        "implausible GFLOP/s: {g}"
    );
}

#[test]
fn report_assembles_consistent_bounds() {
    // Bypass the command (needs a Tauri runtime) and check the assembly
    // helper used by it directly. cores ≠ threads to prove the aggregate uses
    // the worker-pool size (threads), not the hardware core count.
    let r = assemble_report(
        "Test CPU".into(),
        8, // cores
        4, // threads (engine worker pool)
        16_000_000_000,
        8_000_000_000,
        8e9,  // 8 GB/s
        10.0, // 10 GFLOP/s single-thread
    );
    assert_eq!(r.cores, 8);
    assert_eq!(r.threads, 4);
    assert!(
        (r.gemm_gflops - 40.0).abs() < 1e-6,
        "aggregate = single*threads (got {})",
        r.gemm_gflops
    );
    assert!(r.infer_int4 > r.infer_int8 && r.infer_int8 > r.infer_f32);
    assert!(r.train_chinchilla > 0.0 && r.train_fixed1b > 0.0 && r.test_eval > 0.0);
    assert_eq!(r.target_toks, TARGET_TOKS);
}

#[test]
fn mem_bound_is_infinite_when_memory_unknown() {
    assert_eq!(mem_bound_params(0, TRAIN_BYTES_PER_PARAM), f64::INFINITY);
    assert_eq!(mem_bound_params(16_000_000_000, 16.0), 1e9);
}

#[test]
fn training_bound_is_memory_capped_when_ram_is_scarce() {
    // Huge compute, tiny RAM (1 GB): the training bound must collapse to the
    // memory ceiling (1e9 / 16 B ≈ 62.5M params), not the compute figure.
    let r = assemble_report(
        "cpu".into(),
        64,
        64,
        2_000_000_000,
        1_000_000_000,
        50e9,
        200.0,
    );
    let mem_cap = 1_000_000_000.0 / TRAIN_BYTES_PER_PARAM;
    assert!(
        (r.train_chinchilla - mem_cap).abs() < 1.0,
        "chinchilla not RAM-capped: {}",
        r.train_chinchilla
    );
    assert!(
        r.train_fixed1b <= mem_cap + 1.0,
        "fixed not RAM-capped: {}",
        r.train_fixed1b
    );
    // Compute alone (200 GFLOP/s × 64 threads) would have allowed more.
    assert!(train_max_chinchilla(200.0 * 64.0) > mem_cap);
}
