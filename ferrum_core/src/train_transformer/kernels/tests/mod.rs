use super::*;

fn data(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.37 + seed).sin()).collect()
}

fn mat(rows: usize, cols: usize, seed: f32) -> Tensor {
    Tensor::matrix(rows, cols, data(rows * cols, seed)).unwrap()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Central finite differences of the scalar `loss` at `x`, compared with `analytic`.
fn assert_fd(what: &str, x: &[f32], analytic: &[f32], loss: impl Fn(&[f32]) -> f32) {
    assert_eq!(x.len(), analytic.len(), "{what}: gradient length");
    let eps = 1e-2f32;
    for i in 0..x.len() {
        let (mut up, mut down) = (x.to_vec(), x.to_vec());
        up[i] += eps;
        down[i] -= eps;
        let num = (loss(&up) - loss(&down)) / (2.0 * eps);
        let tol = 1e-2 + 1e-2 * num.abs();
        assert!((num - analytic[i]).abs() < tol);
    }
}

const BATCH: usize = 2;

const T: usize = 3;

const HEADS: usize = 2;

const C: usize = 4;

const M: usize = BATCH * T;

mod part_a;
mod part_b;
