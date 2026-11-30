use super::*;

#[test]
fn qlinear_serial_small_path_is_correct() {
    // Below the parallel threshold → serial path (no Arc).
    let (k, n) = (8usize, 8usize);
    let wdata = det_data(k * n, 41);
    let bias = det_data(n, 42);
    let input = Tensor::matrix(1, k, det_data(k, 43)).unwrap();
    let qw = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int8));
    let got = qlinear(&input, &qw, &bias).unwrap();
    let wf = qw.to_f32();
    for j in 0..n {
        let mut want = bias[j];
        for p in 0..k {
            want += input.data[p] * wf[p * n + j];
        }
        assert!((got.data[j] - want).abs() < 1e-3);
    }
}

#[test]
fn qlinear_and_linear_forward_reject_bad_shapes() {
    let bias = vec![0.0; 4];
    let qw = Arc::new(QWeight::from_f32(&det_data(3 * 4, 1), 3, 4, QKind::Int8));
    // input width 5 ≠ weight rows 3
    let bad_in = Tensor::matrix(1, 5, vec![0.0; 5]).unwrap();
    assert!(qlinear(&bad_in, &qw, &bias).is_err());
    // bias length mismatch
    let good_in = Tensor::matrix(1, 3, vec![0.0; 3]).unwrap();
    assert!(qlinear(&good_in, &qw, &[0.0; 2]).is_err());

    let w = Tensor::matrix(3, 4, vec![0.0; 12]).unwrap();
    assert!(linear_forward(&bad_in, &w, &bias).is_err()); // width mismatch
    assert!(linear_forward(&good_in, &w, &[0.0; 2]).is_err()); // bias mismatch
}

#[test]
fn softmax_rows_sums_to_one() {
    let m = Tensor::matrix(2, 3, vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0]).unwrap();
    let p = softmax_rows(&m).unwrap();
    for r in 0..2 {
        let s: f32 = p.data[r * 3..(r + 1) * 3].iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "row {r} sum = {s}");
    }
}

#[test]
fn softmax_monotone_within_row() {
    let m = Tensor::matrix(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
    let p = softmax_rows(&m).unwrap();
    assert!(p.data[0] < p.data[1] && p.data[1] < p.data[2]);
}
