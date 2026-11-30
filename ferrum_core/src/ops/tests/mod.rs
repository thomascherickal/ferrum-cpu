use super::*;

/// Untiled i-p-j reference: `out += A[r0..r1]·B`, ascending `p` per element.
fn block_reference(
    a: &[f32],
    b: &[f32],
    k: usize,
    n: usize,
    r0: usize,
    r1: usize,
    out: &mut [f32],
) {
    for i in r0..r1 {
        for p in 0..k {
            let a_ip = a[i * k + p];
            for j in 0..n {
                out[(i - r0) * n + j] += a_ip * b[p * n + j];
            }
        }
    }
}

fn pseudo(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f32 / 16777216.0 - 0.5
        })
        .collect()
}

/// Straightforward i-p-j reference: for each output element the products
/// are added in ascending `p`, then the bias, which is the order the tiled
/// kernel must keep.
fn reference(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f32> {
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                want[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
        if let Some(bias) = bias {
            for j in 0..n {
                want[i * n + j] += bias[j];
            }
        }
    }
    want
}

// ── Fused Linear + quantized kernels (Opt#1/#2/#3) ────────────────────────
fn det_data(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
