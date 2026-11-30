use super::*;

#[test]
fn transpose_swaps_dims() {
    let m = Tensor::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let t = transpose(&m).unwrap();
    assert_eq!(t.shape, vec![3, 2]);
    assert_eq!(t.data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn sum_axis0_adds_down_columns() {
    let m = Tensor::matrix(2, 3, vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0]).unwrap();
    assert_eq!(sum_axis0(&m).unwrap().data, vec![11.0, 22.0, 33.0]);
}

#[test]
fn scale_multiplies_all() {
    let t = Tensor::vector(vec![1.0, 2.0, 3.0]);
    assert_eq!(scale(&t, 2.0).data, vec![2.0, 4.0, 6.0]);
}

#[test]
fn mul_hadamard() {
    let a = Tensor::vector(vec![2.0, 3.0]);
    let b = Tensor::vector(vec![4.0, 5.0]);
    assert_eq!(mul(&a, &b).unwrap().data, vec![8.0, 15.0]);
}

#[test]
fn argmax_rows_picks_max_per_row() {
    let m = Tensor::matrix(2, 3, vec![0.1, 0.7, 0.2, 0.9, 0.05, 0.05]).unwrap();
    assert_eq!(argmax_rows(&m).unwrap(), vec![1, 0]);
}

#[test]
fn matmul_large_matches_serial_reference() {
    // A matmul big enough to cross the parallel threshold must equal a
    // straightforward serial reference bit-for-bit, regardless of how many
    // threads the row split used.
    let (m, k, n) = (200usize, 80usize, 160usize);
    let a_data: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1)
        .collect();
    let a = Tensor::matrix(m, k, a_data.clone()).unwrap();
    let b = Tensor::matrix(k, n, b_data.clone()).unwrap();

    let got = matmul(&a, &b).unwrap();
    assert_eq!(got.shape, vec![m, n]);

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let a_ip = a_data[i * k + p];
            for j in 0..n {
                want[i * n + j] += a_ip * b_data[p * n + j];
            }
        }
    }
    assert_eq!(
        got.data, want,
        "parallel matmul diverged from serial reference"
    );
}
