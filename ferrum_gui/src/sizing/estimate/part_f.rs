use super::*;

// ── Small pure helpers ───────────────────────────────────────────────────────

/// Piecewise-linear interpolation through `points` (ascending x), clamped at the ends.
pub fn interp(points: &[(f64, f64)], x: f64) -> f64 {
    let (first, last) = (points[0], points[points.len() - 1]);
    if x <= first.0 {
        return first.1;
    }
    if x >= last.0 {
        return last.1;
    }
    let i = points.iter().position(|p| p.0 >= x).unwrap_or(1).max(1);
    let (a, b) = (points[i - 1], points[i]);
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

/// [`interp`] with the x axis on a log scale (parameter counts).
pub(super) fn interp_log(points: &[(f64, f64)], x: f64) -> f64 {
    let logged: Vec<_> = points.iter().map(|p| (p.0.ln(), p.1)).collect();
    interp(&logged, x.max(1.0).ln())
}

/// Bytes of English text per BPE token for a vocabulary of `vocab` (0 = characters).
pub fn bytes_per_token(vocab: usize) -> f64 {
    interp(&BYTES_PER_TOKEN, vocab as f64)
}

/// Matmul-only parameters of a Ferrum net: everything except the token and position tables.
pub(super) fn matmul_params(n: u64, vocab: usize, embed: usize, ctx: usize) -> f64 {
    n.saturating_sub((vocab as u64 + ctx as u64).saturating_mul(embed as u64)) as f64
}

/// Training GFLOP/s at 8 threads for `m` matmul parameters.
pub fn train_gflops_8(m: f64) -> f64 {
    TRAIN_RMAX_GFLOPS * m / (m + TRAIN_M0)
}

/// (compute speed, bandwidth speed) of this machine relative to the reference.
pub(super) fn machine_speed(bench: Option<&Throughput>) -> (f64, f64) {
    match bench {
        Some(b) if b.gemm_single_gflops > 0.0 && b.mem_bw_gbps > 0.0 => (
            (b.gemm_single_gflops / REF_GEMM_SINGLE_GFLOPS).clamp(0.25, 4.0),
            (b.mem_bw_gbps / REF_MEM_BW_GBPS).clamp(0.25, 4.0),
        ),
        _ => (1.0, 1.0),
    }
}

/// Threads that actually run: the request (0 = Ferrum's pool), capped by the logical cores.
pub(super) fn effective_threads(requested: usize, hw: &HardwareInfo) -> usize {
    let want = if requested == 0 {
        hw.ferrum_threads
    } else {
        requested
    };
    want.min(hw.logical_cores).max(1)
}

pub(super) fn mb(bytes: f64) -> f64 {
    bytes / (1024.0 * 1024.0)
}

pub(super) fn quant_bytes_per_param(q: &str) -> f64 {
    match q {
        "int4" | "q4" => 0.5,
        "int8" | "q8" => 1.0,
        _ => 4.0,
    }
}
