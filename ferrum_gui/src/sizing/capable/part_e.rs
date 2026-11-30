/// `flops / secs` in GFLOP/s, 0 when the clock did not advance (or `secs` is not finite).
pub(super) fn gflops(flops: f64, secs: f64) -> f64 {
    if secs > 0.0 && secs.is_finite() {
        flops / 1e9 / secs
    } else {
        0.0
    }
}
