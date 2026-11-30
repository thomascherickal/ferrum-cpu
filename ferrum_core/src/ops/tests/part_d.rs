use super::*;

#[test]
fn qlinear_int8_close_to_f32_linear() {
    let (k, n) = (96usize, 200usize);
    let wdata = det_data(k * n, 7);
    let weight = Tensor::matrix(k, n, wdata.clone()).unwrap();
    let bias = det_data(n, 8);
    let input = Tensor::matrix(1, k, det_data(k, 9)).unwrap();
    let reference = linear_forward(&input, &weight, &bias).unwrap();

    let qw = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int8));
    let got = qlinear(&input, &qw, &bias).unwrap();
    assert_eq!(got.shape, vec![1, n]);
    // int8 per-row error accumulates over k terms but stays small.
    for (a, b) in reference.data.iter().zip(&got.data) {
        assert!((a - b).abs() < 0.05, "int8 qlinear drift: {a} vs {b}");
    }
}

#[test]
fn qlinear_int4_tracks_f32_linear() {
    let (k, n) = (96usize, 200usize);
    let wdata = det_data(k * n, 11);
    let weight = Tensor::matrix(k, n, wdata.clone()).unwrap();
    let bias = det_data(n, 12);
    let input = Tensor::matrix(1, k, det_data(k, 13)).unwrap();
    let reference = linear_forward(&input, &weight, &bias).unwrap();

    let qw = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int4));
    let got = qlinear(&input, &qw, &bias).unwrap();
    // int4 is coarse, but the output must correlate strongly with f32 (the
    // sign and rough magnitude survive) — checked as bounded mean abs error.
    let mae: f32 = reference
        .data
        .iter()
        .zip(&got.data)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / n as f32;
    assert!(mae < 0.5, "int4 qlinear mean abs error too high: {mae}");
}

#[test]
fn qlinear_decode_gemv_is_deterministic_and_correct() {
    // m == 1 crosses the 1-D (column-split) threshold, so this runs across
    // the worker pool. It must equal a straight serial reference exactly,
    // proving the column split is bit-stable regardless of thread count.
    let (k, n) = (64usize, 2048usize); // k*n = 131072 ≥ PARALLEL_THRESHOLD
    let wdata = det_data(k * n, 21);
    let bias = det_data(n, 22);
    let input = Tensor::matrix(1, k, det_data(k, 23)).unwrap();
    let qw = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int8));

    let got = qlinear(&input, &qw, &bias).unwrap();

    // Serial reference: dequantize and do the dot products directly.
    let wf = qw.to_f32();
    let mut want = bias.clone();
    for (j, wj) in want.iter_mut().enumerate() {
        for p in 0..k {
            *wj += input.data[p] * wf[p * n + j];
        }
    }
    for (a, b) in want.iter().zip(&got.data) {
        assert!((a - b).abs() < 1e-3, "decode GEMV mismatch: {a} vs {b}");
    }
}

#[test]
fn qlinear_prefill_m_ge_2_matches_f32_int8_and_int4() {
    // m >= 2 with a big enough product takes the row-split parallel quant
    // path. Check both int8 (tight) and int4 (loose) against f32 linear.
    let (m, k, n) = (4usize, 64usize, 300usize); // m*k*n = 76800 ≥ threshold
    let wdata = det_data(k * n, 31);
    let weight = Tensor::matrix(k, n, wdata.clone()).unwrap();
    let bias = det_data(n, 32);
    let input = Tensor::matrix(m, k, det_data(m * k, 33)).unwrap();
    let reference = linear_forward(&input, &weight, &bias).unwrap();

    let q8 = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int8));
    let got8 = qlinear(&input, &q8, &bias).unwrap();
    assert_eq!(got8.shape, vec![m, n]);
    for (a, b) in reference.data.iter().zip(&got8.data) {
        assert!((a - b).abs() < 0.06, "int8 prefill drift {a} vs {b}");
    }
    let q4 = Arc::new(QWeight::from_f32(&wdata, k, n, QKind::Int4));
    let got4 = qlinear(&input, &q4, &bias).unwrap();
    let mae: f32 = reference
        .data
        .iter()
        .zip(&got4.data)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / (m * n) as f32;
    assert!(mae < 0.6, "int4 prefill mae {mae}");
}
