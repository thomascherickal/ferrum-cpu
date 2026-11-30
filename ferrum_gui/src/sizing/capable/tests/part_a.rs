use super::*;

#[test]
fn a_benchmark_scales_the_estimates_only_when_trusted() {
    let slot = std::sync::Mutex::new(None);
    record_bench(&slot, 12.0, 8e9, false);
    assert!(slot.lock().unwrap().is_none());
    record_bench(&slot, 12.0, 8e9, true);
    let t = slot.lock().unwrap().unwrap();
    assert_eq!((t.gemm_single_gflops, t.mem_bw_gbps), (12.0, 8.0));
}

#[test]
fn the_load_cap_is_infinite_when_memory_or_precision_is_unknown() {
    assert_eq!(load_cap_params(0, 4.0), f64::INFINITY);
    assert_eq!(load_cap_params(1 << 30, 0.0), f64::INFINITY);
    assert!(load_cap_params(1 << 30, 4.0).is_finite());
}

#[test]
fn infer_bound_orders_by_precision() {
    // Smaller bytes-per-param => more params fit the same bandwidth budget.
    let bw = 10e9; // 10 GB/s
    let i4 = infer_max_params(bw, BPP_INT4);
    let i8 = infer_max_params(bw, BPP_INT8);
    let f32 = infer_max_params(bw, BPP_F32);
    assert!(
        i4 > i8 && i8 > f32,
        "expected int4 > int8 > f32, got {i4} {i8} {f32}"
    );
}

#[test]
fn infer_bound_scales_with_bandwidth() {
    let lo = infer_max_params(5e9, BPP_INT8);
    let hi = infer_max_params(20e9, BPP_INT8);
    assert!(
        hi > lo * 3.0,
        "4x bandwidth should give ~4x params: {lo} {hi}"
    );
}

#[test]
fn infer_bound_anchor_is_plausible() {
    // Manual.md §13.4: ~1B params at int4 decodes ~7 tok/s. At 3 tok/s the
    // ceiling should sit above 1B and below ~10B for a typical ~8 GB/s CPU.
    let n = infer_max_params(8e9, BPP_INT4);
    assert!(n > 1e9 && n < 1e10, "anchor implausible: {n}");
}

#[test]
fn train_bounds_scale_with_flops() {
    assert!(train_max_chinchilla(200.0) > train_max_chinchilla(50.0));
    assert!(train_max_fixed(200.0) > train_max_fixed(50.0));
    assert!(test_max_params(200.0) > test_max_params(50.0));
}

#[test]
fn chinchilla_is_sqrt_shaped() {
    // 4x the FLOP budget should ~double the Chinchilla param bound (sqrt law).
    let a = train_max_chinchilla(50.0);
    let b = train_max_chinchilla(200.0);
    let ratio = b / a;
    assert!((ratio - 2.0).abs() < 0.05, "expected ~2x, got {ratio}");
}

#[test]
fn degenerate_inputs_do_not_panic() {
    for &bad in &[0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(infer_max_params(bad, BPP_INT8), 0.0);
        assert_eq!(train_max_chinchilla(bad), 0.0);
        assert_eq!(train_max_fixed(bad), 0.0);
        assert_eq!(test_max_params(bad), 0.0);
    }
    assert_eq!(infer_max_params(10e9, 0.0), 0.0);
}

#[test]
fn mem_bandwidth_is_positive_and_sane() {
    let bw = measure_mem_bandwidth();
    // Best-of-N timing makes this load-independent; the floor (0.25 GB/s)
    // is still far above a broken result (0, or a bytes/secs mix-up) and
    // below any real machine, even a debug build on a loaded runner.
    // Under cargo-llvm-cov (it sets CARGO_LLVM_COV for the test run) the
    // instrumented copy loop measured 0.16-0.21 GB/s on CI, so there only
    // a positive, finite result is required.
    let floor = std::env::var_os("CARGO_LLVM_COV").map_or(2.5e8, |_| 0.0);
    assert!(
        bw.is_finite() && bw > floor && bw < 2e12,
        "implausible bandwidth: {bw} B/s"
    );
}

#[test]
fn gflops_handles_degenerate_clocks() {
    assert_eq!(gflops(4e9, 2.0), 2.0);
    for secs in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(gflops(4e9, secs), 0.0, "{secs}");
    }
}
