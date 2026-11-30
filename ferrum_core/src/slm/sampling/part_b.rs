/// Core logits sampler (I2): repetition penalty → temperature softmax → top-k →
/// top-p (nucleus) → renormalise → sample.
///
/// `recent` lists token IDs in the current context; the repetition penalty
/// down-weights their logits (dividing positive logits / multiplying negative
/// ones by `repetition_penalty`, the standard CTRL scheme). With
/// `SamplingParams::with_temperature` (top_k=0, top_p=1, penalty=1, recent
/// ignored) this draws exactly one `rng.next_f32()` from the temperature softmax
/// — bit-identical to the pre-I2 sampler.
/// Index of the largest value, the **first** on ties (what llama.cpp's greedy
/// sampler and `torch.argmax` return); `0` for an empty slice.
pub(crate) fn argmax_first(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in xs.iter().enumerate() {
        if x.total_cmp(&xs[best]).is_gt() {
            best = i;
        }
    }
    best
}

/// Inverse-CDF draw: the first index whose running mass reaches `r`. Rounding can leave the
/// total a hair under `r`; fall back to the last index that has any mass, and never pick a
/// token that top-k / top-p zeroed out (not even for `r == 0`).
pub(super) fn pick_by_mass(probs: &[f32], r: f32) -> usize {
    let mut cumsum = 0.0f32;
    let mut last = 0;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last = i;
            cumsum += p;
            if r <= cumsum {
                return i;
            }
        }
    }
    last
}
