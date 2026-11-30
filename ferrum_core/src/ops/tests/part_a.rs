use super::*;

#[test]
fn matmul_block_is_bitwise_the_untiled_reference_for_every_edge_shape() {
    // Rows/cols below, at and above the register tile, and k/n beyond the
    // KC/NC panels (with partial last panels), on a block that starts at r0 > 0
    // and onto a non-zero (bias-like) output.
    let shapes = [
        (1, 1, 1),
        (1, 7, 5),
        (MR - 1, 3, NR - 1),
        (MR, 5, NR),
        (MR + 1, 9, NR + 1),
        (2 * MR + 3, 11, 2 * NR + 5),
        (MR + 2, KC + 17, NC + 9),
        (3, 2 * KC + 1, 2 * NC + 3),
    ];
    for (rows, k, n) in shapes {
        let r0 = 2;
        let m = r0 + rows;
        let a = pseudo(m * k, 7 + rows as u32);
        let b = pseudo(k * n, 99 + n as u32);
        let init = pseudo(rows * n, 5);
        let (mut got, mut want) = (init.clone(), init);
        matmul_block(&a, &b, k, n, r0, m, &mut got);
        block_reference(&a, &b, k, n, r0, m, &mut want);
        assert!(got == want, "rows {rows} k {k} n {n}: tiled kernel differs");
    }
}

#[test]
fn matmul_block_is_invariant_to_how_rows_are_split() {
    let (m, k, n) = (37usize, 61usize, 53usize);
    let (a, b) = (pseudo(m * k, 1), pseudo(k * n, 2));
    let mut whole = vec![0.25f32; m * n];
    matmul_block(&a, &b, k, n, 0, m, &mut whole);
    for cuts in [vec![0, 1, m], vec![0, 3, 4, 5, 6, 30, m], vec![0, 17, m]] {
        let mut got = vec![0.25f32; m * n];
        for w in cuts.windows(2) {
            matmul_block(&a, &b, k, n, w[0], w[1], &mut got[w[0] * n..w[1] * n]);
        }
        assert!(got == whole, "split {cuts:?} differs");
    }
}

#[test]
fn matmul_1x3_by_3x1() {
    let a = Tensor::matrix(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
    let b = Tensor::matrix(3, 1, vec![1.0, 0.0, -1.0]).unwrap();
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.shape, vec![1, 1]);
    assert_eq!(c.data[0], -2.0);
}

#[test]
fn matmul_2x2() {
    let a = Tensor::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::matrix(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.data, vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn matmul_dim_mismatch_errors() {
    let a = Tensor::matrix(2, 3, vec![0.0; 6]).unwrap();
    let b = Tensor::matrix(2, 2, vec![0.0; 4]).unwrap();
    assert!(matches!(matmul(&a, &b), Err(InferError::DimMismatch(_))));
}

#[test]
fn add_bias_per_row() {
    let m = Tensor::matrix(2, 2, vec![1.0, 1.0, 1.0, 1.0]).unwrap();
    let b = Tensor::vector(vec![10.0, 20.0]);
    let out = add_bias(&m, &b).unwrap();
    assert_eq!(out.data, vec![11.0, 21.0, 11.0, 21.0]);
}

#[test]
fn add_bias_wrong_length() {
    let m = Tensor::matrix(2, 2, vec![0.0; 4]).unwrap();
    let b = Tensor::vector(vec![1.0]);
    assert!(add_bias(&m, &b).is_err());
}

#[test]
fn add_elementwise() {
    let a = Tensor::vector(vec![1.0, 2.0]);
    let b = Tensor::vector(vec![3.0, 4.0]);
    assert_eq!(add(&a, &b).unwrap().data, vec![4.0, 6.0]);
}

#[test]
fn add_shape_mismatch() {
    let a = Tensor::vector(vec![1.0]);
    let b = Tensor::vector(vec![1.0, 2.0]);
    assert!(add(&a, &b).is_err());
}
