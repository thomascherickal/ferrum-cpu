//! Shared helpers: deterministic matrices, the best-of timer and table rows.
use std::time::{Duration, Instant};

use ferrum_core::Tensor;

/// Fill an `rows × cols` tensor with deterministic pseudo-random values in
/// `[-1, 1)` (xorshift64 — no `rng` coupling, no all-equal data that could let
/// the optimizer or cache behave unrealistically).
pub(crate) fn rand_matrix(rows: usize, cols: usize, seed: &mut u64) -> Tensor {
    let n = rows * cols;
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        // top 24 bits → [0, 2) → [-1, 1)
        data.push((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
    }
    Tensor::matrix(rows, cols, data).expect("matrix dims")
}

/// Run `f` once to warm up, then repeatedly until `budget` elapses (always at
/// least one timed iteration). Returns the best (minimum) observed duration —
/// the standard low-noise estimate for a throughput micro-benchmark — and the
/// iteration count.
pub(crate) fn time_best<F: FnMut()>(budget: Duration, mut f: F) -> (Duration, u64) {
    f(); // warm up: allocator, caches, lazy worker-pool spawn
    let mut best = Duration::MAX;
    let mut iters = 0u64;
    let start = Instant::now();
    loop {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed());
        iters += 1;
        if start.elapsed() >= budget {
            break;
        }
    }
    (best, iters)
}

pub(crate) fn gemm_row(m: usize, k: usize, n: usize, best: Duration, iters: u64) {
    let s = best.as_secs_f64();
    let gflops = 2.0 * m as f64 * k as f64 * n as f64 / s / 1e9;
    println!(
        "  [{m:>5}×{k:<5}]·[{k:>5}×{n:<5}]  {:>9.3} ms  {:>7.1} GFLOP/s   ({iters} iters)",
        s * 1e3,
        gflops,
    );
}

pub(crate) fn gemv_row(label: &str, k: usize, n: usize, best: Duration, iters: u64) {
    let s = best.as_secs_f64();
    // Decode is dominated by streaming the weight matrix W[k×n] once per token.
    let bytes = k as f64 * n as f64 * 4.0;
    let gbps = bytes / s / 1e9;
    println!(
        "  {label:<20} W[{k:>5}×{n:<5}]  {:>9.1} µs/call  {:>6.1} GB/s   ({iters} iters)",
        s * 1e6,
        gbps,
    );
}

/// One row of the quantized-decode table: time `qlinear` for an `m=1` GEMV and
/// report the **packed** bytes streamed (the real bandwidth ceiling at this
/// precision) — this is the Opt#1 (packed weights) + Opt#2 (column-split GEMV)
/// path, which the f32 `matmul` rows above never exercise.
pub(crate) fn qgemv_row(label: &str, kind: &str, packed_bytes: usize, best: Duration, iters: u64) {
    let s = best.as_secs_f64();
    let gbps = packed_bytes as f64 / s / 1e9;
    println!(
        "  {label:<16} {kind:<4} {:>6.2} MB packed  {:>9.1} µs/call  {:>6.1} GB/s   ({iters} iters)",
        packed_bytes as f64 / 1e6,
        s * 1e6,
        gbps,
    );
}
