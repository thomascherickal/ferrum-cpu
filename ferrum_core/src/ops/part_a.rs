use super::*;

/// Cache-tiling panel sizes for [`matmul_block`]. A `KC × NC` panel of `B`
/// (256×256 f32 = 256 KB) is reused across every row of the current block before
/// the next panel is streamed, which removes the ~2× "cache cliff" the untiled
/// i-k-j kernel hit once `B` overflowed cache at ≥2048² (see Manual.md §13.3).
pub(super) const KC: usize = 256;

pub(super) const NC: usize = 256;

/// Register-tile shape (output rows × columns held in registers).
pub(super) const MR: usize = 4;

pub(super) const NR: usize = 8;

/// Accumulate rows `r0..r1` of an `[m, n]` matmul `A·B` (A is `[m, k]`, B is
/// `[k, n]`) into `out`, which holds those rows indexed locally (row `i` at
/// `(i - r0) * n`) and **must be pre-initialised** (to zero, or to a bias row so
/// the epilogue is fused — see [`linear_forward`]). Shared by the serial and
/// pooled paths so the arithmetic is written once.
///
/// The loop is tiled over the `k` and `n` dimensions so a `KC × NC` block of `B`
/// stays hot while it is reused across the block's rows. For any fixed `(i, j)`
/// the contraction still sums `p` in ascending order, so the result is
/// **bit-for-bit identical** to the untiled kernel and to the serial reference.
pub(super) fn matmul_block(
    a: &[f32],
    b: &[f32],
    k: usize,
    n: usize,
    r0: usize,
    r1: usize,
    out: &mut [f32],
) {
    let mut jj = 0;
    while jj < n {
        let j1 = (jj + NC).min(n);
        let mut pp = 0;
        while pp < k {
            let p1 = (pp + KC).min(k);
            let mut i = r0;
            while i + MR <= r1 {
                let mut j = jj;
                while j + NR <= j1 {
                    micro_tile(a, b, k, n, i, r0, j, pp, p1, out);
                    j += NR;
                }
                if j < j1 {
                    edge_rows(a, b, k, n, i, i + MR, r0, j, j1, pp, p1, out);
                }
                i += MR;
            }
            if i < r1 {
                edge_rows(a, b, k, n, i, r1, r0, jj, j1, pp, p1, out);
            }
            pp = p1;
        }
        jj = j1;
    }
}

/// Register tile: `MR` rows × `NR` columns of the output accumulate in local
/// arrays (so each loaded `B` vector serves `MR` rows) over `p in pp..p1`, in
/// ascending order, onto the values already in `out`: the same additions in the
/// same order as [`edge_rows`], so the result is bit-for-bit unchanged.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn micro_tile(
    a: &[f32],
    b: &[f32],
    k: usize,
    n: usize,
    i: usize,
    r0: usize,
    j: usize,
    pp: usize,
    p1: usize,
    out: &mut [f32],
) {
    let mut acc = [[0.0f32; NR]; MR];
    for (r, row) in acc.iter_mut().enumerate() {
        let o = (i + r - r0) * n + j;
        row.copy_from_slice(&out[o..o + NR]);
    }
    let a_rows: [&[f32]; MR] = std::array::from_fn(|r| &a[(i + r) * k + pp..(i + r) * k + p1]);
    for (q, p) in (pp..p1).enumerate() {
        let bs: &[f32; NR] = b[p * n + j..p * n + j + NR].try_into().unwrap();
        for r in 0..MR {
            let av = a_rows[r][q];
            for c in 0..NR {
                acc[r][c] += av * bs[c];
            }
        }
    }
    for (r, row) in acc.iter().enumerate() {
        let o = (i + r - r0) * n + j;
        out[o..o + NR].copy_from_slice(row);
    }
}
