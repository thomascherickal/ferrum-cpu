use super::*;
use crate::tensor::Tensor;

#[test]
fn mse_perfect_prediction_zero_loss() {
    let p = Tensor::matrix(2, 1, vec![1.0, 2.0]).unwrap();
    let (loss, _) = mse(&p, &[1.0, 2.0]).unwrap();
    assert!(loss < 1e-7, "{loss}");
}
#[test]
fn mse_gradient_finite_difference() {
    let targets = [0.5f32, -0.3];
    let base = vec![0.7f32, -0.1];
    let (_, grad) = mse(&Tensor::matrix(2, 1, base.clone()).unwrap(), &targets).unwrap();
    let eps = 1e-3f32;
    for k in 0..2 {
        let mut p = base.clone();
        p[k] += eps;
        let (lp, _) = mse(&Tensor::matrix(2, 1, p).unwrap(), &targets).unwrap();
        let mut m = base.clone();
        m[k] -= eps;
        let (lm, _) = mse(&Tensor::matrix(2, 1, m).unwrap(), &targets).unwrap();
        let numeric = (lp - lm) / (2.0 * eps);
        assert!((numeric - grad.data[k]).abs() < 1e-3);
    }
}
