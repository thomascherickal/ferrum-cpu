use super::{rmsnorm_backward_row, rmsnorm_forward_row, rope_apply, silu, silu_grad};
use crate::llm::{RopeScaling, RopeType};
use crate::llm_train::test_support::det;

#[test]
fn non_finite_loss_is_a_diverged_error_with_the_train_wording() {
    assert!(super::check_loss_finite(2.5).is_ok());
    for bad in [f32::NAN, f32::INFINITY] {
        let e = super::check_loss_finite(bad).unwrap_err();
        assert!(matches!(e, crate::error::InferError::Diverged(_)), "{e:?}");
        let s = e.to_string();
        assert!(
            s.starts_with("training diverged: the loss became ")
                && s.ends_with("lower --lr or set --clip"),
            "{s}"
        );
    }
}

#[test]
fn cross_entropy_of_nan_logits_is_nan() {
    let logits = [f32::NAN, 0.0, 1.0, 0.5, 0.0, 1.0];
    let (loss, _) = super::cross_entropy(&logits, &[0, 1], 3);
    assert!(loss.is_nan(), "loss {loss}");
}

#[test]
fn rmsnorm_backward_matches_finite_difference() {
    let d = 6;
    let x = det(d, 1);
    let w = det(d, 2).iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let dy = det(d, 3);
    let (_, inv) = rmsnorm_forward_row(&x, &w, 1e-5);
    let mut dw = vec![0.0; d];
    let dx = rmsnorm_backward_row(&dy, &x, &w, inv, &mut dw);
    let loss = |x: &[f32], w: &[f32]| {
        let (y, _) = rmsnorm_forward_row(x, w, 1e-5);
        y.iter().zip(&dy).map(|(a, b)| a * b).sum::<f32>()
    };
    let eps = 1e-3;
    for i in 0..d {
        let mut xp = x.clone();
        xp[i] += eps;
        let mut xm = x.clone();
        xm[i] -= eps;
        let fd = (loss(&xp, &w) - loss(&xm, &w)) / (2.0 * eps);
        assert!((fd - dx[i]).abs() < 1e-2, "dx[{i}] fd={fd} got={}", dx[i]);
        let mut wp = w.clone();
        wp[i] += eps;
        let mut wm = w.clone();
        wm[i] -= eps;
        let fdw = (loss(&x, &wp) - loss(&x, &wm)) / (2.0 * eps);
        assert!((fdw - dw[i]).abs() < 1e-2, "dw[{i}] fd={fdw} got={}", dw[i]);
    }
}

#[test]
fn silu_grad_matches_finite_difference() {
    for &g in &[-2.0f32, -0.5, 0.0, 0.7, 3.0] {
        let fd = (silu(g + 1e-3) - silu(g - 1e-3)) / 2e-3;
        assert!((fd - silu_grad(g)).abs() < 1e-3, "silu' at {g}");
    }
}

#[test]
fn rope_transpose_is_the_inverse_rotation() {
    let mut x = det(8, 5);
    let orig = x.clone();
    rope_apply(
        &mut x,
        2,
        4,
        4,
        3,
        10000.0,
        RopeType::Norm,
        &RopeScaling::default(),
        false,
    );
    rope_apply(
        &mut x,
        2,
        4,
        4,
        3,
        10000.0,
        RopeType::Norm,
        &RopeScaling::default(),
        true,
    );
    for (a, b) in x.iter().zip(&orig) {
        assert!((a - b).abs() < 1e-5);
    }
}
