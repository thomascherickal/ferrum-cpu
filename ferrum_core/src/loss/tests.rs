use super::*;
use crate::tensor::Tensor;

#[test]
fn perfect_prediction_near_zero_loss() {
    let logits = Tensor::matrix(1, 3, vec![100.0, 0.0, 0.0]).unwrap();
    let (loss, _) = softmax_cross_entropy(&logits, &[0]).unwrap();
    assert!(loss < 1e-4, "loss = {loss}");
}

#[test]
fn uniform_logits_give_log_vocab_loss() {
    let logits = Tensor::matrix(1, 4, vec![0.0; 4]).unwrap();
    let (loss, _) = softmax_cross_entropy(&logits, &[0]).unwrap();
    assert!((loss - (4.0f32).ln()).abs() < 1e-5, "loss = {loss}");
}

#[test]
fn target_out_of_range_errors() {
    let logits = Tensor::matrix(1, 3, vec![0.0; 3]).unwrap();
    assert!(softmax_cross_entropy(&logits, &[5]).is_err());
}

#[test]
fn target_count_mismatch_errors() {
    let logits = Tensor::matrix(2, 3, vec![0.0; 6]).unwrap();
    assert!(softmax_cross_entropy(&logits, &[0]).is_err()); // 1 target for batch of 2
}

#[test]
fn gradient_finite_difference() {
    let base = vec![0.3f32, -1.2, 0.7, 2.1, -0.5, 0.1];
    let targets = [2usize, 0];
    let logits = Tensor::matrix(2, 3, base.clone()).unwrap();
    let (_, grad) = softmax_cross_entropy(&logits, &targets).unwrap();

    let eps = 1e-3f32;
    for k in 0..base.len() {
        let mut plus = base.clone();
        plus[k] += eps;
        let mut minus = base.clone();
        minus[k] -= eps;
        let lp = softmax_cross_entropy(&Tensor::matrix(2, 3, plus).unwrap(), &targets)
            .unwrap()
            .0;
        let lm = softmax_cross_entropy(&Tensor::matrix(2, 3, minus).unwrap(), &targets)
            .unwrap()
            .0;
        let numeric = (lp - lm) / (2.0 * eps);
        assert!((numeric - grad.data[k]).abs() < 5e-4);
    }
}

#[test]
fn gradient_shape_matches_logits() {
    let logits = Tensor::matrix(3, 5, vec![0.0; 15]).unwrap();
    let (_, grad) = softmax_cross_entropy(&logits, &[0, 1, 2]).unwrap();
    assert_eq!(grad.shape, logits.shape);
}

#[test]
fn loss_decreases_after_gradient_step() {
    let mut logits_data = vec![0.0f32; 3];
    let targets = [1usize];
    let lr = 1.0f32;
    let (loss0, grad) = softmax_cross_entropy(
        &Tensor::matrix(1, 3, logits_data.clone()).unwrap(),
        &targets,
    )
    .unwrap();
    for (l, &g) in logits_data.iter_mut().zip(&grad.data) {
        *l -= lr * g;
    }
    let (loss1, _) =
        softmax_cross_entropy(&Tensor::matrix(1, 3, logits_data).unwrap(), &targets).unwrap();
    assert!(loss1 < loss0, "loss did not decrease: {loss0} → {loss1}");
}
