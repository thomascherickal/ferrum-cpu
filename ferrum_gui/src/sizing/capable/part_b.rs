use super::*;

/// Usable training/eval compute budget (FLOPs) within the 24h wall clock.
/// `gflops` is the aggregate GEMM throughput across all worker threads.
pub(super) fn flop_budget(gflops: f64) -> f64 {
    if !finite_pos(gflops) {
        return 0.0;
    }
    gflops * 1e9 * TRAIN_SECS * TRAIN_EFFICIENCY
}

/// Max trainable params, compute-optimal: training FLOPs ~ `6*N*T` with
/// `T = 20*N`, so `N = sqrt(B / (6*ratio))`.
pub fn train_max_chinchilla(gflops: f64) -> f64 {
    let b = flop_budget(gflops);
    (b / (6.0 * CHINCHILLA_RATIO)).sqrt()
}

/// Max params trainable on a `tokens`-token corpus within the wall-clock
/// budget (compute only): `N = B / (6·T)`.
pub fn train_max_on_corpus(gflops: f64, tokens: f64) -> f64 {
    if !finite_pos(tokens) {
        return 0.0;
    }
    flop_budget(gflops) / (6.0 * tokens)
}

/// Max trainable params on a fixed [`FIXED_TRAIN_TOKENS`] corpus.
pub fn train_max_fixed(gflops: f64) -> f64 {
    train_max_on_corpus(gflops, FIXED_TRAIN_TOKENS)
}

/// Max params evaluable (forward-only, `2*N*T`) over [`EVAL_TOKENS`] within 24h.
pub fn test_max_params(gflops: f64) -> f64 {
    flop_budget(gflops) / (2.0 * EVAL_TOKENS)
}

// ── Report assembly + Tauri command ──────────────────────────────────────────
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CapabilityReport {
    pub cpu: String,
    pub cores: usize,
    pub threads: usize,
    pub mem_total: u64,
    pub mem_avail: u64,
    /// Measured memory bandwidth (GB/s).
    pub mem_bw_gbps: f64,
    /// Aggregate GEMM throughput across all worker threads (GFLOP/s).
    pub gemm_gflops: f64,
    pub infer_int4: f64,
    pub infer_int8: f64,
    pub infer_f32: f64,
    pub train_chinchilla: f64,
    pub train_fixed1b: f64,
    pub test_eval: f64,
    pub load_int4: f64,
    pub load_int8: f64,
    pub load_f32: f64,
    /// Fine-tune range, RAM-capped: `lo` = [`FINETUNE_TOKENS_LO`]-token corpus,
    /// `hi` = [`FINETUNE_TOKENS_HI`]-token corpus.
    pub finetune_lo: f64,
    pub finetune_hi: f64,
    // Assumptions echoed so the dialog can show its own workings.
    pub target_toks: f64,
    pub train_hours: f64,
    pub eval_tokens: f64,
    pub fixed_train_tokens: f64,
    pub chinchilla_ratio: f64,
    pub finetune_tokens_lo: f64,
    pub finetune_tokens_hi: f64,
    pub load_fraction: f64,
}
