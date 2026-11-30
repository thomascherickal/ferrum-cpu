use super::*;

/// Losses (with the non-finite warnings), optimizers, shape-checked ops and normalizer fitting.
pub(in super::super) fn trace_losses_optimizers_and_ops(count: &dyn Fn(&str) -> usize) {
    // Losses, including the non-finite warnings.
    let logits = Tensor::matrix(2, 3, vec![1.0, 2.0, 3.0, 0.5, 0.1, -0.3]).unwrap();
    let (loss, _) = softmax_cross_entropy(&logits, &[2, 0]).unwrap();
    assert!(loss.is_finite());
    // An empty batch divides 0 by 0: the only way this loss ever goes non-finite.
    let empty = Tensor::matrix(0, 3, vec![]).unwrap();
    let (nan_loss, _) = softmax_cross_entropy(&empty, &[]).unwrap();
    assert!(nan_loss.is_nan());
    assert!(count("returned NaN loss") >= 1);
    let preds = Tensor::matrix(2, 1, vec![0.5, 1.5]).unwrap();
    let (m, _) = mse(&preds, &[1.0, 1.0]).unwrap();
    assert!((m - 0.25).abs() < 1e-6);
    let nan_preds = Tensor::matrix(1, 1, vec![f32::NAN]).unwrap();
    assert!(mse(&nan_preds, &[1.0]).unwrap().0.is_nan());
    assert!(count("MSE returned NaN loss") >= 1);
    assert!(mse(&logits, &[0.0, 0.0]).is_err()); // more than one output column
    assert!(mse(&preds, &[0.0]).is_err()); // wrong number of targets

    // Optimizers.
    let mut p = Tensor::vector(vec![1.0, 2.0]);
    let g = Tensor::vector(vec![0.1, 0.2]);
    let mut vel = Tensor::vector(vec![0.0, 0.0]);
    Sgd::with_momentum(0.1, 0.9)
        .step(&mut p, &g, &mut vel)
        .unwrap();
    assert!(count("[optim::Sgd::step]") >= 3);
    let (mut m1, mut v1) = (Tensor::vector(vec![0.0; 2]), Tensor::vector(vec![0.0; 2]));
    Adam::new(0.01)
        .step(1, &mut p, &g, &mut m1, &mut v1)
        .unwrap();

    // Shape-checked elementwise ops report their error.
    let x = Tensor::matrix(2, 3, vec![-1.0, 0.5, 2.0, 0.0, 1.0, -2.0]).unwrap();
    assert!(ferrum_core::ops::mul(&x, &g).is_err());
    assert_eq!(x.rank(), 2);

    // Fitting a normalizer narrates per-column statistics, summarising wide inputs.
    let wide = Tensor::matrix(2, 10, (0..20).map(|v| v as f32).collect()).unwrap();
    let norm = ferrum_core::Normalizer::fit(&wide).unwrap();
    assert_eq!(norm.means.len(), 10);
    assert!(count("... (2 more columns)") >= 1);
}
