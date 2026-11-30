use super::*;

/// Every dispatch path (serial, pooled, scoped at 1 to 8 row blocks) must
/// equal the reference bit for bit, for shapes that do not divide the
/// register tile or the row split, with and without a bias, and for the
/// transposed operands the backward pass multiplies.
#[test]
fn every_matmul_path_matches_reference_for_odd_shapes_and_thread_counts() {
    let shapes = [
        (1, 1, 1),
        (1, 7, 5),
        (2, 3, 9),
        (3, 5, 7),
        (5, 1, 13),
        (7, 33, 3),
        (17, 33, 9),
        (31, 64, 47),
        (130, 67, 45),
        (257, 9, 130),
    ];
    for (idx, &(m, k, n)) in shapes.iter().enumerate() {
        let a = det_data(m * k, 11 + idx as u64);
        let b = det_data(k * n, 101 + idx as u64);
        let bias = det_data(n, 1001 + idx as u64);
        for bias in [None, Some(bias.as_slice())] {
            let want = reference(&a, &b, bias, (m, k, n));
            assert_eq!(
                matmul_pooled(&a, &b, bias, (m, k, n)),
                want,
                "pooled {m}x{k}x{n}"
            );
            assert_eq!(
                matmul_rows(&a, &b, bias, (m, k, n)),
                want,
                "matmul_rows {m}x{k}x{n}"
            );
            for threads in 1..=8 {
                let got = crate::parallel::run_scoped_with(threads, m, n, |r0, r1, block| {
                    matmul_bias_block(&a, &b, bias, (k, n), (r0, r1), block);
                });
                let has_bias = bias.is_some();
                assert_eq!(got, want, "{m}x{k}x{n} threads={threads} bias={has_bias}");
            }
        }
        // The transposed operands of the backward pass: (aᵀ)ᵀ·b through the
        // public op on transposed storage.
        let t = transpose(&Tensor::matrix(m, k, a.clone()).unwrap()).unwrap();
        let bt = Tensor::matrix(k, n, b.clone()).unwrap();
        let again = matmul(&transpose(&t).unwrap(), &bt).unwrap();
        assert_eq!(
            again.data,
            reference(&a, &b, None, (m, k, n)),
            "{m}x{k}x{n}"
        );
    }
}

/// A product past `SCOPED_MIN_COST` takes the scoped path through the public
/// ops and still equals the reference (same bits whether or not threads exist).
#[test]
fn scoped_size_matmul_and_linear_match_reference() {
    let (m, k, n) = (150usize, 300usize, 500usize);
    assert!(crate::parallel::prefers_scoped(m * k * n));
    let a = det_data(m * k, 5);
    let b = det_data(k * n, 6);
    let bias = det_data(n, 7);
    let at = Tensor::matrix(m, k, a.clone()).unwrap();
    let bt = Tensor::matrix(k, n, b.clone()).unwrap();
    assert_eq!(
        matmul(&at, &bt).unwrap().data,
        reference(&a, &b, None, (m, k, n))
    );
    assert_eq!(
        linear_forward(&at, &bt, &bias).unwrap().data,
        reference(&a, &b, Some(&bias), (m, k, n))
    );
}

#[test]
fn linear_forward_matches_add_bias_matmul_bitwise() {
    // Large enough to cross the parallel threshold; the fused, tiled path
    // must equal the old add_bias(matmul(..)) byte-for-byte.
    let (m, k, n) = (40usize, 70usize, 130usize);
    let input = Tensor::matrix(m, k, det_data(m * k, 1)).unwrap();
    let weight = Tensor::matrix(k, n, det_data(k * n, 2)).unwrap();
    let bias = det_data(n, 3);
    let want = add_bias(
        &matmul(&input, &weight).unwrap(),
        &Tensor::vector(bias.clone()),
    )
    .unwrap();
    let got = linear_forward(&input, &weight, &bias).unwrap();
    assert_eq!(got.shape, want.shape);
    assert_eq!(
        got.data, want.data,
        "fused linear diverged from add_bias(matmul)"
    );
}
