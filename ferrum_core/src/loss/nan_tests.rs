use super::*;
use crate::tensor::Tensor;

#[test]
fn clamp_prob_keeps_nan_and_floors_zero() {
    assert!(clamp_prob(f32::NAN).is_nan());
    assert_eq!(clamp_prob(0.0), 1e-12);
    assert_eq!(clamp_prob(0.25), 0.25);
}

#[test]
fn nan_logits_give_nan_loss_not_a_finite_one() {
    let logits = Tensor::matrix(1, 3, vec![f32::NAN, 0.0, 1.0]).unwrap();
    let (loss, _) = softmax_cross_entropy(&logits, &[1]).unwrap();
    assert!(loss.is_nan(), "loss {loss}");
}
