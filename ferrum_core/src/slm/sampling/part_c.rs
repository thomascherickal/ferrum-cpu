use super::*;

pub(crate) fn sample_with_params(
    logits: &[f32],
    params: &SamplingParams,
    recent: &[usize],
    rng: &mut Rng,
) -> usize {
    let n = logits.len();

    // 1. Repetition penalty on the raw logits of already-seen unique tokens.
    let mut work: Vec<f32> = logits.to_vec();
    if (params.repetition_penalty - 1.0).abs() > f32::EPSILON && params.repetition_penalty > 0.0 {
        let mut seen = vec![false; n];
        for &tok in recent {
            if let Some(flag) = seen.get_mut(tok) {
                if !*flag {
                    *flag = true;
                    let l = &mut work[tok];
                    *l = if *l > 0.0 {
                        *l / params.repetition_penalty
                    } else {
                        *l * params.repetition_penalty
                    };
                }
            }
        }
    }

    // Temperature <= 0 is exact argmax (greedy decoding); no RNG draw.
    if params.temperature <= 0.0 {
        return argmax_first(&work);
    }
    let t = params.temperature.max(0.01);

    // 2. Temperature softmax (numerically stable).
    let max = work.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = work.iter().map(|&l| ((l - max) / t).exp()).collect();
    let sum: f32 = probs.iter().sum();
    // `sum <= threshold || NaN` — a degenerate/non-finite softmax mass triggers
    // the random fallback (equivalent to the previous `!(sum > 1e-10)`).
    if sum.is_nan() || sum <= 1e-10 {
        let fallback = rng.next_u64() as usize % n;
        vprintln!(
            "[slm::sample] ⚠️  Near-zero softmax sum, random fallback idx={}",
            fallback
        );
        return fallback;
    }
    for p in &mut probs {
        *p /= sum;
    }

    // 3. top-k: zero out everything below the k-th largest probability.
    if params.top_k > 0 && params.top_k < n {
        let mut sorted = probs.clone();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let threshold = sorted[params.top_k - 1];
        for p in &mut probs {
            if *p < threshold {
                *p = 0.0;
            }
        }
    }

    // 4. top-p (nucleus): keep the smallest high-prob set reaching `top_p`.
    if params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f32;
        let mut keep = vec![false; n];
        for &i in &order {
            keep[i] = true; // always keep at least the top token
            cum += probs[i];
            if cum >= params.top_p {
                break;
            }
        }
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep[i] {
                *p = 0.0;
            }
        }
    }

    // 5. Renormalise the surviving mass and sample.
    // The top token always survives and carries at least 1/n of a unit mass, so
    // `sum2` is never zero or NaN here.
    let sum2: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum2;
    }
    pick_by_mass(&probs, rng.next_f32())
}
