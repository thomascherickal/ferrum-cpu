use super::*;

#[test]
fn plain_sgd_descends() {
    let opt = Sgd::new(0.1);
    let mut p = Tensor::vector(vec![2.0]);
    let g = Tensor::vector(vec![10.0]);
    let mut v = Tensor::zeros(vec![1]);
    opt.step(&mut p, &g, &mut v).unwrap();
    assert!((p.data[0] - 1.0).abs() < 1e-6);
}

#[test]
fn momentum_accumulates_over_steps() {
    let opt = Sgd::with_momentum(1.0, 0.9);
    let mut p = Tensor::vector(vec![0.0]);
    let g = Tensor::vector(vec![1.0]);
    let mut v = Tensor::zeros(vec![1]);
    opt.step(&mut p, &g, &mut v).unwrap(); // v=1,   p=-1
    opt.step(&mut p, &g, &mut v).unwrap(); // v=1.9, p=-2.9
    assert!((v.data[0] - 1.9).abs() < 1e-6);
    assert!((p.data[0] + 2.9).abs() < 1e-6);
}

#[test]
fn shape_mismatch_errors() {
    let opt = Sgd::new(0.1);
    let mut p = Tensor::vector(vec![1.0, 2.0]);
    let g = Tensor::vector(vec![1.0]);
    let mut v = Tensor::zeros(vec![2]);
    assert!(opt.step(&mut p, &g, &mut v).is_err());
}

#[test]
fn zero_lr_no_update() {
    let opt = Sgd::new(0.0);
    let mut p = Tensor::vector(vec![5.0]);
    let g = Tensor::vector(vec![100.0]);
    let mut v = Tensor::zeros(vec![1]);
    opt.step(&mut p, &g, &mut v).unwrap();
    assert_eq!(p.data[0], 5.0);
}

#[test]
fn adam_first_step_moves_by_lr() {
    // With bias correction, the very first Adam step is ≈ lr (for eps≈0).
    let opt = Adam::new(0.1);
    let mut p = Tensor::vector(vec![1.0]);
    let g = Tensor::vector(vec![3.0]);
    let mut m = Tensor::zeros(vec![1]);
    let mut v = Tensor::zeros(vec![1]);
    opt.step(1, &mut p, &g, &mut m, &mut v).unwrap();
    assert!((p.data[0] - 0.9).abs() < 1e-4, "got {}", p.data[0]);
}

#[test]
fn adam_minimises_quadratic() {
    // Minimise f(x) = (x - 3)², gradient 2(x - 3).
    let opt = Adam::new(0.1);
    let mut p = Tensor::vector(vec![0.0]);
    let mut m = Tensor::zeros(vec![1]);
    let mut v = Tensor::zeros(vec![1]);
    for t in 1..=500u64 {
        let g = Tensor::vector(vec![2.0 * (p.data[0] - 3.0)]);
        opt.step(t, &mut p, &g, &mut m, &mut v).unwrap();
    }
    assert!((p.data[0] - 3.0).abs() < 0.01, "converged to {}", p.data[0]);
}

#[test]
fn adam_shape_mismatch_errors() {
    let opt = Adam::new(0.1);
    let mut p = Tensor::vector(vec![1.0, 2.0]);
    let g = Tensor::vector(vec![1.0]);
    let mut m = Tensor::zeros(vec![2]);
    let mut v = Tensor::zeros(vec![2]);
    assert!(opt.step(1, &mut p, &g, &mut m, &mut v).is_err());
}

// ── AdamW weight decay (T7) ───────────────────────────────────────────────
#[test]
fn adamw_decoupled_decay_shrinks_toward_zero() {
    // With a zero gradient the Adam step is 0, so only the decoupled decay
    // acts: param -= lr · weight_decay · param.
    let opt = Adam::with_weight_decay(0.1, 0.5);
    let mut p = Tensor::vector(vec![10.0]);
    let g = Tensor::zeros(vec![1]);
    let mut m = Tensor::zeros(vec![1]);
    let mut v = Tensor::zeros(vec![1]);
    opt.step(1, &mut p, &g, &mut m, &mut v).unwrap();
    // 10 − 0.1·0.5·10 = 9.5
    assert!((p.data[0] - 9.5).abs() < 1e-5, "got {}", p.data[0]);
}
