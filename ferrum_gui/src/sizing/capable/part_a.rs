// ── Modeling constants ───────────────────────────────────────────────────────
/// Bytes per stored parameter at each precision (token-embedding nuance ignored
/// at the headline level — see the design doc).
pub const BPP_INT4: f64 = 0.5;

pub const BPP_INT8: f64 = 1.0;

pub const BPP_F32: f64 = 4.0;

/// Sustained decode rate (tokens/sec) the inference bound is solved for.
pub const TARGET_TOKS: f64 = 3.0;

/// Wall-clock budget for the training / eval bounds: 24 hours, in seconds.
pub const TRAIN_SECS: f64 = 24.0 * 3600.0;

/// Fixed-corpus training assumption (tokens).
pub const FIXED_TRAIN_TOKENS: f64 = 1e9;

/// Held-out eval corpus assumption (tokens).
pub const EVAL_TOKENS: f64 = 1e7;

/// Tokens-per-parameter for the compute-optimal (Chinchilla) training bound.
pub const CHINCHILLA_RATIO: f64 = 20.0;

/// Fraction of raw stream bandwidth that weight-streaming (m=1 GEMV) decode
/// actually achieves. Calibrated against Manual.md §13.4 (~7 tok/s @ 1B int4):
/// decode reaches only a portion of peak stream bandwidth.
pub const DECODE_EFFICIENCY: f64 = 0.35;

/// Fraction of aggregate peak GEMM throughput a real training step sustains
/// (imperfect parallel scaling + non-GEMM work).
pub const TRAIN_EFFICIENCY: f64 = 0.5;

/// Resident bytes per parameter **during training**: this engine's optimizer
/// keeps four f32 tensors per weight — the master, the gradient, and Adam's two
/// moments — so a trainable model needs ≈16 B/param in RAM (activations extra).
pub const TRAIN_BYTES_PER_PARAM: f64 = 16.0;

/// Resident bytes per parameter for forward-only **eval** (fp32 weights).
pub const EVAL_BYTES_PER_PARAM: f64 = 4.0;

/// Usable share of available RAM for holding model weights (matches the 90%
/// convention every RAM guard in this app uses).
pub const LOAD_FRACTION: f64 = 0.9;

/// Fine-tune corpus range: a large fine-tune (the range's low end)…
pub const FINETUNE_TOKENS_LO: f64 = 1e7;

/// …and a small one (the range's high end).
pub const FINETUNE_TOKENS_HI: f64 = 1e6;

// ── Pure bound math ──────────────────────────────────────────────────────────
pub(super) fn finite_pos(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Max parameters that fit in `mem_avail` bytes at `bytes_per_param`. Returns
/// `+∞` when memory is unknown (`0`), so a later `min` leaves the compute bound
/// untouched rather than collapsing it to zero.
pub(super) fn mem_bound_params(mem_avail: u64, bytes_per_param: f64) -> f64 {
    if mem_avail == 0 || !finite_pos(bytes_per_param) {
        return f64::INFINITY;
    }
    mem_avail as f64 / bytes_per_param
}

/// Max params whose weights fit in usable free RAM at `bytes_per_param`.
/// Returns 0.0 when memory is unknown — this is a *display* bound (shown as
/// "—"), unlike the ∞-sentinel cap conventions used for `min`-ing.
pub fn load_max_params(mem_avail: u64, bytes_per_param: f64) -> f64 {
    if mem_avail == 0 || !finite_pos(bytes_per_param) {
        return 0.0;
    }
    LOAD_FRACTION * mem_avail as f64 / bytes_per_param
}

/// Load ceiling as a CAP: like [`load_max_params`] but +∞ when memory is
/// unknown, so a `min` leaves the other bound untouched.
pub(super) fn load_cap_params(mem_avail: u64, bytes_per_param: f64) -> f64 {
    if mem_avail == 0 || !finite_pos(bytes_per_param) {
        return f64::INFINITY;
    }
    LOAD_FRACTION * mem_avail as f64 / bytes_per_param
}

/// Max parameters decodable at >= [`TARGET_TOKS`], bandwidth-bound: each decoded
/// token streams every weight once, so `tok/s = bw / (N * bytes_per_param)`.
pub fn infer_max_params(bw_bytes_per_s: f64, bytes_per_param: f64) -> f64 {
    if !finite_pos(bw_bytes_per_s) || !finite_pos(bytes_per_param) {
        return 0.0;
    }
    (bw_bytes_per_s * DECODE_EFFICIENCY) / (TARGET_TOKS * bytes_per_param)
}
