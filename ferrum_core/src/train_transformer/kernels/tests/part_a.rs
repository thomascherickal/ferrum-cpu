use super::*;

#[test]
fn linear_fwd_adds_the_bias_to_every_row() {
    let x = Tensor::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let w = Tensor::matrix(2, 1, vec![10.0, 100.0]).unwrap();
    let y = linear_fwd(&x, &w, &Tensor::vector(vec![0.5])).unwrap();
    assert_eq!(y.data, vec![210.5, 430.5]);
}

#[test]
fn linear_bwd_matches_finite_differences() {
    let (x, w, b) = (mat(3, 4, 0.1), mat(4, 2, 0.5), Tensor::vector(data(2, 0.9)));
    let r = data(6, 1.3); // dL/dy for L = Σ r ⊙ y
    let dy = Tensor::matrix(3, 2, r.clone()).unwrap();
    let (dw, db, dx) = linear_bwd(&x, &w, &dy).unwrap();
    let loss = |x: &Tensor, w: &Tensor, b: &Tensor| dot(&linear_fwd(x, w, b).unwrap().data, &r);
    assert_fd("dx", &x.data, &dx.data, |v| {
        loss(&Tensor::matrix(3, 4, v.to_vec()).unwrap(), &w, &b)
    });
    assert_fd("dw", &w.data, &dw.data, |v| {
        loss(&x, &Tensor::matrix(4, 2, v.to_vec()).unwrap(), &b)
    });
    assert_fd("db", &b.data, &db.data, |v| {
        loss(&x, &w, &Tensor::vector(v.to_vec()))
    });
    // matmul_bwd is the bias-free half of the same thing.
    let (dw2, dx2) = matmul_bwd(&x, &w, &dy).unwrap();
    assert_eq!((dw2.data, dx2.data), (dw.data, dx.data));
}

#[test]
fn ln_fwd_normalises_each_row_then_applies_gain_and_bias() {
    let x = Tensor::matrix(2, 4, vec![1.0, 2.0, 3.0, 4.0, -5.0, 0.0, 5.0, 10.0]).unwrap();
    let g = Tensor::vector(vec![2.0; 4]);
    let b = Tensor::vector(vec![1.0; 4]);
    let (y, xhat, inv_std) = ln_fwd(&x, &g, &b).unwrap();
    assert_eq!(inv_std.len(), 2);
    for r in 0..2 {
        let row = &xhat.data[r * 4..r * 4 + 4];
        let mean = row.iter().sum::<f32>() / 4.0;
        let var = row.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3, "row {r}");
    }
    for (yv, xh) in y.data.iter().zip(&xhat.data) {
        assert!((yv - (2.0 * xh + 1.0)).abs() < 1e-6);
    }
    // var of [1,2,3,4] is 1.25, so inv_std = 1/sqrt(1.25 + eps).
    assert!((inv_std[0] - 1.0 / (1.25f32 + LN_EPS).sqrt()).abs() < 1e-6);
}

#[test]
fn ln_bwd_matches_finite_differences() {
    let (x, g, b) = (
        mat(3, 5, 0.2),
        Tensor::vector(data(5, 2.0)),
        Tensor::vector(data(5, 3.0)),
    );
    let r = data(15, 0.7);
    let (_, xhat, inv_std) = ln_fwd(&x, &g, &b).unwrap();
    let dy = Tensor::matrix(3, 5, r.clone()).unwrap();
    let (dx, dg, db) = ln_bwd(&dy, &xhat, &inv_std, &g).unwrap();
    let loss = |x: &Tensor, g: &Tensor, b: &Tensor| dot(&ln_fwd(x, g, b).unwrap().0.data, &r);
    assert_fd("dx", &x.data, &dx.data, |v| {
        loss(&Tensor::matrix(3, 5, v.to_vec()).unwrap(), &g, &b)
    });
    assert_fd("dg", &g.data, &dg.data, |v| {
        loss(&x, &Tensor::vector(v.to_vec()), &b)
    });
    assert_fd("db", &b.data, &db.data, |v| {
        loss(&x, &g, &Tensor::vector(v.to_vec()))
    });
}

#[test]
fn transpose_a_helper_matches_a_plain_loop_serial_and_pooled() {
    // 3x5x4 runs serially; 64x64x32 crosses the pool threshold.
    for (m, n, k) in [(3, 5, 4), (64, 64, 32)] {
        let a = data(k * m, 0.1); // [k, m]
        let b = data(k * n, 0.7); // [k, n]
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for r in 0..k {
                for j in 0..n {
                    want[i * n + j] += a[r * m + i] * b[r * n + j];
                }
            }
        }
        assert_eq!(
            matmul_transpose_a_helper(&a, &b, m, n, k),
            want,
            "{m}x{n}x{k}"
        );
    }
}
