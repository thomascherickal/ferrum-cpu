use super::*;

/// Regression (audit 2026-11-05, A1): a negative or NaN id saturated to token 0.
#[test]
fn forward_rejects_negative_and_nan_ids() {
    let emb = Embedding::new(3, 4, 2, vec![0.0; 6], vec![0.0; 8]).unwrap();
    for bad in [-1.0, -0.6, f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 3.0] {
        let x = Tensor::matrix(1, 2, vec![1.0, bad]).unwrap();
        assert!(emb.forward(&x).is_err(), "id {bad} was accepted");
    }
    // -0.4 rounds to -0.0, which is token 0.
    let x = Tensor::matrix(1, 2, vec![-0.4, 2.0]).unwrap();
    assert!(emb.forward(&x).is_ok());
}
