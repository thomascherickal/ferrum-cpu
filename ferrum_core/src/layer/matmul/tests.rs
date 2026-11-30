use super::*;

fn data(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.37 + seed).sin()).collect()
}

/// Plain triple loop in the helpers' own summation order (p ascending), so the
/// comparison is exact.
fn reference(
    a: &[f32],
    b_at: impl Fn(usize, usize) -> f32,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += a[i * k + p] * b_at(p, j);
            }
            out[i * n + j] = s;
        }
    }
    out
}

#[test]
fn helpers_match_a_plain_loop_below_and_above_the_parallel_threshold() {
    // 3x5x4 runs serially; 64x64x32 (cost 2^17) crosses the pool threshold.
    for (m, n, k) in [(3, 5, 4), (64, 64, 32), (1, 7, 3)] {
        let a = data(m * k, 0.1);
        let b = data(k * n, 0.7); // [k, n]
        let bt = data(n * k, 0.7); // [n, k]
        let want = reference(&a, |p, j| b[p * n + j], m, n, k);
        assert_eq!(
            matmul_naive_helper(&a, &b, m, n, k),
            want,
            "naive {m}x{n}x{k}"
        );
        let want_t = reference(&a, |p, j| bt[j * k + p], m, n, k);
        assert_eq!(
            matmul_transpose_b_helper(&a, &bt, m, n, k),
            want_t,
            "transpose {m}x{n}x{k}"
        );
    }
}

#[test]
fn empty_dimensions_give_zeros_or_nothing() {
    assert!(matmul_naive_helper(&[], &[], 0, 3, 2).is_empty());
    assert_eq!(matmul_naive_helper(&[], &[], 2, 2, 0), vec![0.0; 4]);
    assert_eq!(matmul_transpose_b_helper(&[], &[], 2, 2, 0), vec![0.0; 4]);
}
