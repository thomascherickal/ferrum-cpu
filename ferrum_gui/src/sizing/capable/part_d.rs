use super::*;

/// Keep a measurement for the time estimates, if `trusted` (an optimized build measured it).
pub(super) fn record_bench(
    slot: &std::sync::Mutex<Option<crate::sizing::estimate::Throughput>>,
    gemm_single: f64,
    bw_bytes_per_s: f64,
    trusted: bool,
) {
    if trusted {
        *crate::infra::lock(slot) = Some(crate::sizing::estimate::Throughput {
            gemm_single_gflops: gemm_single,
            mem_bw_gbps: bw_bytes_per_s / 1e9,
        });
    }
}

// ── Live micro-benchmark ─────────────────────────────────────────────────────
/// Stream a ~256 MB buffer with a reduction to estimate usable memory
/// bandwidth (bytes/sec). Bandwidth-bound CPU decode is governed by this.
pub fn measure_mem_bandwidth() -> f64 {
    const N: usize = 64 * 1024 * 1024; // 64M f32 = 256 MB
    const REPS: usize = 5;
    let buf = vec![1.0f32; N];

    // Warm pages/caches so the timed loop measures steady-state bandwidth.
    let mut warm = 0.0f32;
    for &x in buf.iter().step_by(4096) {
        warm += x;
    }
    black_box(warm);

    // Time each pass on its own and keep the fastest: a pass that lost the CPU
    // to another process only under-reports, so the best pass is the machine's
    // real streaming rate (and the figure no longer depends on test/UI load).
    let mut best = f64::INFINITY;
    let mut acc = 0.0f32;
    for _ in 0..REPS {
        let start = Instant::now();
        let mut s = 0.0f32;
        for &x in &buf {
            s += x;
        }
        best = best.min(start.elapsed().as_secs_f64());
        acc += s;
    }
    black_box(acc);

    bytes_per_sec(N * 4, best)
}

/// `bytes / secs`, 0 when the clock did not advance (or `secs` is not finite).
pub(super) fn bytes_per_sec(bytes: usize, secs: f64) -> f64 {
    if secs > 0.0 && secs.is_finite() {
        bytes as f64 / secs
    } else {
        0.0
    }
}

/// Time a single-threaded square matmul (cache-friendly i-k-j order) to
/// estimate sustained GEMM throughput in GFLOP/s (FLOPs = 2*n^3).
pub fn measure_gemm_gflops() -> f64 {
    const N: usize = 512;
    // Non-uniform, deterministic inputs: all-ones data lets the optimizer
    // simplify the products and overstate throughput, so seed varied values
    // (and black_box them) to measure a realistic mixed-data matmul.
    let a: Vec<f32> = (0..N * N).map(|i| (i % 7) as f32 * 0.5 + 0.1).collect();
    let b: Vec<f32> = (0..N * N).map(|i| (i % 13) as f32 * 0.25 + 0.2).collect();
    let mut c = vec![0.0f32; N * N];
    black_box(&a);
    black_box(&b);

    // Time the product in row blocks and rate the fastest one: a block that
    // lost the CPU to another process only under-reports (same idea as the
    // best-of-N pass in `measure_mem_bandwidth`), and the total work is unchanged.
    const BLOCK: usize = 64;
    let mut best = f64::INFINITY;
    for i0 in (0..N).step_by(BLOCK) {
        let start = Instant::now();
        for i in i0..i0 + BLOCK {
            for k in 0..N {
                let aik = a[i * N + k];
                let brow = &b[k * N..k * N + N];
                let crow = &mut c[i * N..i * N + N];
                for j in 0..N {
                    crow[j] += aik * brow[j];
                }
            }
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    black_box(&c);

    gflops(2.0 * (BLOCK * N * N) as f64, best)
}
