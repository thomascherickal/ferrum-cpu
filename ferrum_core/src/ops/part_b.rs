use super::*;

/// Plain i-p-j accumulation for the rows `ia..ib` and columns `ja..jb` that do
/// not fill a register tile.
#[allow(clippy::too_many_arguments)]
pub(super) fn edge_rows(
    a: &[f32],
    b: &[f32],
    k: usize,
    n: usize,
    ia: usize,
    ib: usize,
    r0: usize,
    ja: usize,
    jb: usize,
    pp: usize,
    p1: usize,
    out: &mut [f32],
) {
    for i in ia..ib {
        let a_row = i * k;
        let o_base = (i - r0) * n;
        for p in pp..p1 {
            let a_ip = a[a_row + p];
            let b_row = p * n;
            let o = &mut out[o_base + ja..o_base + jb];
            let bs = &b[b_row + ja..b_row + jb];
            for (ov, &bv) in o.iter_mut().zip(bs) {
                *ov += a_ip * bv;
            }
        }
    }
}

/// Rows `r0..r1` of `A·B` (`A` `[m, k]`, `B` `[k, n]`) plus an optional bias row,
/// written into `block` (those rows, indexed locally, starting at zero). The one
/// kernel behind every path below: the bias is added after the contraction of
/// the row finishes, as the fused epilogue of [`linear_forward`].
pub(super) fn matmul_bias_block(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    (k, n): (usize, usize),
    (r0, r1): (usize, usize),
    block: &mut [f32],
) {
    matmul_block(a, b, k, n, r0, r1, block);
    if let Some(bias) = bias.filter(|_| n > 0) {
        for row in block.chunks_exact_mut(n) {
            for (ov, &bv) in row.iter_mut().zip(bias) {
                *ov += bv;
            }
        }
    }
}

/// `A·B (+ bias)` as a fresh `[m, n]` buffer, on as many threads as the work is
/// worth, split by output rows (so the result is bit-identical at any thread
/// count):
///
/// * small work runs serially on the calling thread, with no copy;
/// * mid-sized work goes to the persistent pool, which needs owned inputs, so
///   `A`, `B` and the bias are copied into `Arc`s first;
/// * large work ([`crate::parallel::prefers_scoped`]) runs on scoped threads that
///   borrow `A` and `B`, with no copy at all and no per-block buffers.
pub(super) fn matmul_rows(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f32> {
    let cost = m.saturating_mul(k).saturating_mul(n);
    if !crate::parallel::should_parallelize(m, cost) {
        let mut out = vec![0.0f32; m * n];
        matmul_bias_block(a, b, bias, (k, n), (0, m), &mut out);
        out
    } else if crate::parallel::prefers_scoped(cost) {
        crate::parallel::run_scoped(m, n, |r0, r1, block| {
            matmul_bias_block(a, b, bias, (k, n), (r0, r1), block);
        })
    } else {
        matmul_pooled(a, b, bias, (m, k, n))
    }
}

/// The persistent-pool path of [`matmul_rows`]: copies the operands into `Arc`s
/// because the pool's threads outlive the call.
pub(super) fn matmul_pooled(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f32> {
    let a = Arc::<[f32]>::from(a);
    let b = Arc::<[f32]>::from(b);
    let bias = bias.map(Arc::<[f32]>::from);
    crate::parallel::run(m, n, move |r0, r1, block| {
        matmul_bias_block(&a, &b, bias.as_deref(), (k, n), (r0, r1), block);
    })
}
