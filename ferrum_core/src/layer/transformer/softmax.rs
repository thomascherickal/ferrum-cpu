//! Scaled, causally masked row softmax of one head's attention scores.

/// Scale `s` (`[t, t]`), mask the future (`j > i`) and softmax each row in place.
pub(super) fn causal_softmax(s: &mut [f32], t: usize, head_scale: f32) {
    // Scale and apply causal mask
    for i in 0..t {
        for j in 0..t {
            let idx = i * t + j;
            s[idx] *= head_scale;
            if j > i {
                s[idx] = f32::NEG_INFINITY; // Causal mask
            }
        }
    }

    // Softmax row-wise
    for i in 0..t {
        let base = i * t;
        let row = &mut s[base..base + t];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for val in row.iter_mut() {
            let e = (*val - max).exp();
            *val = e;
            sum += e;
        }
        for val in row.iter_mut() {
            *val /= sum;
        }
    }
}
