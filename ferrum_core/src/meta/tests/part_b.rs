use super::*;

#[test]
fn normalizer_fit_transform_and_target_scaling() {
    // Two features and a regression target in the last column.
    let x = Tensor::matrix(
        4,
        3,
        vec![
            1.0, 10.0, 100.0, //
            2.0, 10.0, 200.0, //
            3.0, 10.0, 300.0, //
            4.0, 10.0, 400.0,
        ],
    )
    .unwrap();
    let n = Normalizer::fit(&x).unwrap();
    assert_eq!(n.means, vec![2.5, 10.0, 250.0]);
    // A constant column has std 0, which is replaced by 1 (no division by zero).
    assert_eq!(n.stds[1], 1.0);
    assert!((n.stds[0] - 1.118034).abs() < 1e-5);

    let t = n.transform(&x).unwrap();
    let col0: f32 = (0..4).map(|r| t.at(r, 0)).sum();
    assert!(col0.abs() < 1e-5);
    assert_eq!(t.at(0, 1), 0.0);

    // Features only (one column fewer than the fit) is accepted; other widths are not.
    assert!(n.transform_row(&[2.5, 10.0]).is_ok());
    assert!(n.transform_row(&[2.5]).is_err());
    let row = n.transform_row(&[2.5, 10.0, 250.0]).unwrap();
    assert!(row.data.iter().all(|v| v.abs() < 1e-6));

    let z = n.normalise_target(350.0);
    assert!((n.denormalise_target(z) - 350.0).abs() < 1e-3);
    assert!((z - (100.0 / n.stds[2])).abs() < 1e-5);

    // encode/decode keeps the statistics.
    let back = Normalizer::decode(&n.encode()).unwrap();
    assert_eq!(back.means, n.means);
}

#[test]
fn normalizer_fit_traces_every_column_when_verbose() {
    let _g = crate::verbose::TEST_GUARD.lock().expect("lock");
    let prev = crate::verbose::is_verbose();
    crate::verbose::set_verbose(true);
    // At most 8 columns: all are traced. More than 8: the rest are summarised.
    for cols in [3, 10] {
        let x = Tensor::matrix(2, cols, vec![1.0; 2 * cols]).unwrap();
        assert_eq!(Normalizer::fit(&x).unwrap().means.len(), cols);
    }
    crate::verbose::set_verbose(prev);
}

#[test]
fn normalizer_fit_rejects_empty_input_and_decode_rejects_malformed_text() {
    assert!(Normalizer::fit(&Tensor::matrix(0, 2, vec![]).unwrap()).is_err());
    // Decode rejects malformed text.
    assert!(Normalizer::decode("1.0").is_err());
    assert!(Normalizer::decode("x,1.0").is_err());
    assert!(Normalizer::decode("1.0,y").is_err());
}
