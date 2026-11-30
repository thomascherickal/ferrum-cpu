//! Float-buffer diagnostics for the verbose trace: min/max/mean and NaN/Inf warnings.

use super::log_line;

/// Helper: compute basic statistics (min, max, mean) of a float slice.
/// Returns `(min, max, mean)`. For empty slices returns `(0, 0, 0)`.
pub fn stats(data: &[f32]) -> (f32, f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in data {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum += v as f64;
    }
    (min, max, (sum / data.len() as f64) as f32)
}

/// Helper: check for any NaN or Inf values and print a warning.
/// Returns `true` if any bad values are found.
pub fn check_nan_inf(data: &[f32], label: &str) -> bool {
    let nan_count = data.iter().filter(|v| v.is_nan()).count();
    let inf_count = data.iter().filter(|v| v.is_infinite()).count();
    if nan_count > 0 || inf_count > 0 {
        log_line(&format!(
            "[ferrum_core::WARN] ⚠️  {} contains {} NaN, {} Inf out of {} elements!",
            label,
            nan_count,
            inf_count,
            data.len()
        ));
        return true;
    }
    false
}
