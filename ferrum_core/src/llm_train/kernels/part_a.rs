use super::*;

/// `y[r,o] = Σ_i x[r,i]·W[i,o] + b[o]`.
pub(in super::super) fn lin_forward(lin: &Linear, x: &[f32], rows: usize) -> Vec<f32> {
    let (k, n) = (lin.in_features(), lin.out_features());
    let (w, b) = (&lin.weight.data, &lin.bias.data);
    let mut y = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..r * k + k];
        let yr = &mut y[r * n..r * n + n];
        yr.copy_from_slice(b);
        for (i, &xi) in xr.iter().enumerate() {
            let wr = &w[i * n..i * n + n];
            for (o, &wio) in wr.iter().enumerate() {
                yr[o] += xi * wio;
            }
        }
    }
    y
}

/// Backward of [`lin_forward`]: accumulates `dW`/`db` into `g`, returns `dX`.
pub(in super::super) fn lin_backward(
    lin: &Linear,
    x: &[f32],
    dy: &[f32],
    rows: usize,
    g: &mut LinBuf,
) -> Vec<f32> {
    let (k, n) = (lin.in_features(), lin.out_features());
    let w = &lin.weight.data;
    let mut dx = vec![0.0f32; rows * k];
    for r in 0..rows {
        let xr = &x[r * k..r * k + k];
        let dyr = &dy[r * n..r * n + n];
        let dxr = &mut dx[r * k..r * k + k];
        // An empty `g.b` is a frozen placeholder bias: no gradient.
        for (b, &dyo) in g.b.iter_mut().zip(dyr) {
            *b += dyo;
        }
        for i in 0..k {
            let wr = &w[i * n..i * n + n];
            let dwr = &mut g.w[i * n..i * n + n];
            let xi = xr[i];
            let mut acc = 0.0f32;
            for o in 0..n {
                acc += dyr[o] * wr[o];
                dwr[o] += xi * dyr[o];
            }
            dxr[i] = acc;
        }
    }
    dx
}

/// RMSNorm of one row: `(y, inv)` with `inv = 1/sqrt(mean(x²)+eps)`.
pub(in super::super) fn rmsnorm_forward_row(x: &[f32], w: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let d = x.len();
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / d as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    ((0..d).map(|i| x[i] * inv * w[i]).collect(), inv)
}

/// Backward of RMSNorm for one row; adds the weight gradient into `dw`, returns
/// `dx`. With `g_i = dy_i·w_i`: `dx_j = inv·g_j − (inv³·x_j/d)·Σ_i g_i x_i`.
pub(in super::super) fn rmsnorm_backward_row(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    inv: f32,
    dw: &mut [f32],
) -> Vec<f32> {
    let d = x.len();
    let mut gx = 0.0f32;
    for i in 0..d {
        gx += dy[i] * w[i] * x[i];
        dw[i] += dy[i] * x[i] * inv;
    }
    let inv3 = inv * inv * inv / d as f32;
    (0..d)
        .map(|j| inv * dy[j] * w[j] - inv3 * x[j] * gx)
        .collect()
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(in super::super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// d/dx silu(x) = σ(x)·(1 + x·(1−σ(x))).
pub(in super::super) fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}
