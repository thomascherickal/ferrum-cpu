// ── Measured reference constants (see module docs) ───────────────────────────

/// Single-thread GEMM rate of the capability micro-benchmark on the reference
/// machine: median of 5 runs of `capable::measure_gemm_gflops` built with `-O`.
pub const REF_GEMM_SINGLE_GFLOPS: f64 = 17.1;
/// Memory-stream rate of `capable::measure_mem_bandwidth` there (same runs).
pub const REF_MEM_BW_GBPS: f64 = 3.76;

/// Training speed, 8 threads, as effective GFLOP/s of `6*M + 12*L*T*C` FLOPs per
/// token, where `M` counts matmul parameters: `R(M) = 28 * M / (M + 120k)`.
/// Fitted to the four rows of Manual §6.7 (0.17M..6.9M params: 14.4, 20, 22.8
/// and 25.7 GFLOP/s; the formula gives 14.7, 21.5, 25.1 and 27.4) and checked
/// against a fresh run (18.5, 26 and 44 GFLOP/s for the 0.17M, 1.3M and 6.9M models).
pub(super) const TRAIN_RMAX_GFLOPS: f64 = 28.0;
pub(super) const TRAIN_M0: f64 = 120_000.0;
/// No Ferrum model trains or evaluates slower than this many effective GFLOP/s
/// at any thread count: a 7k-matmul-parameter model measured 7.4 GFLOP/s on one
/// thread (30 epochs of a 3 KB corpus in 0.44 s, 2026-10-26), and the
/// formula above would otherwise say 0.7 for it. Used as a floor, rounded down.
pub(super) const TRAIN_FLOOR_GFLOPS: f64 = 6.0;
/// Speed-up relative to 8 threads: 2,900 / 6,058 / 6,764 / 7,090 tokens/s at
/// 1 / 2 / 4 / 8 threads (Manual §13.2).
pub(super) const TRAIN_THREAD_SCALE: [(f64, f64); 4] =
    [(1.0, 0.409), (2.0, 0.854), (4.0, 0.954), (8.0, 1.0)];
/// Held-out evaluation speed relative to 8 threads (Manual §13.2: 2.28 / 1.71 /
/// 1.91 / 1.55 s, smoothed to be monotone).
pub(super) const EVAL_THREAD_SCALE: [(f64, f64); 4] =
    [(1.0, 0.68), (2.0, 0.85), (4.0, 0.92), (8.0, 1.0)];
/// Generation of a small model is a chain of small dependent matmuls at about
/// 3 GFLOP/s whatever the thread count (Manual §13.2: 0.256-0.291 ms/token for
/// the 0.5M model; a fresh run gave 3.2-5 GFLOP/s).
pub(super) const GEN_GFLOPS: f64 = 3.0;
/// Bytes of English text per BPE token by vocabulary size, measured by
/// evaluating `Manual.md` (127,924 bytes) with tokenizers trained on it.
pub(super) const BYTES_PER_TOKEN: [(f64, f64); 6] = [
    (0.0, 1.005),
    (300.0, 1.307),
    (512.0, 1.813),
    (1024.0, 2.332),
    (2048.0, 2.849),
    (4096.0, 3.333),
];
/// Llama/Qwen-class BPE vocabularies: the usual ~4 characters per token for
/// English. An assumption, not measured here.
pub(super) const LLAMA_BYTES_PER_TOKEN: f64 = 4.0;
