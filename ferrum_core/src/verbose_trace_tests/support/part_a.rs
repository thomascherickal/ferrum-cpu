use super::*;

/// Activations, linear (float and quantized), flatten, layer norm, embedding, a transformer block
/// and a Sequential, each narrating its work.
pub(in super::super) fn trace_layers(count: &dyn Fn(&str) -> usize) {
    // Every activation, including the softmax and SiLU paths.
    let x = Tensor::matrix(2, 3, vec![-1.0, 0.5, 2.0, 0.0, 1.0, -2.0]).unwrap();
    for tag in 0..=5u8 {
        let a = Activation::from_tag(tag).unwrap();
        assert_eq!(ActivationLayer::new(a).forward(&x).unwrap().shape, x.shape);
    }
    assert!(count("[activation::apply]") >= 6);

    // Linear: float and quantized weights, then a flatten and a layer norm.
    let w = vec![0.1, -0.2, 0.3, 0.4, 0.5, -0.6];
    let lin = Linear::new(3, 2, w.clone(), vec![0.0, 0.1]).unwrap();
    assert_eq!(lin.forward(&x).unwrap().shape, vec![2, 2]);
    let qlin = Linear::quantized(
        3,
        2,
        QWeight::from_f32(&w, 3, 2, QKind::Int8),
        vec![0.0, 0.1],
    )
    .unwrap();
    assert_eq!(qlin.forward(&x).unwrap().shape, vec![2, 2]);
    assert_eq!(qlin.weight_f32().len(), 6);
    assert!(Linear::quantized(3, 2, QWeight::from_f32(&w, 3, 2, QKind::Int8), vec![0.0]).is_err());
    assert!(
        Linear::quantized(2, 3, QWeight::from_f32(&w, 3, 2, QKind::Int8), vec![0.0; 3]).is_err()
    );
    assert_eq!(Flatten::new().forward(&x).unwrap().shape, vec![1, 6]);
    let ln = LayerNorm::new(3, vec![1.0; 3], vec![0.0; 3]).unwrap();
    assert_eq!(ln.forward(&x).unwrap().shape, vec![2, 3]);

    // Embedding and a full transformer block (two sequences of four positions).
    let emb = Embedding::new(5, 4, 8, vec![0.1; 40], vec![0.01; 32]).unwrap();
    let tokens = Tensor::matrix(2, 4, vec![0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]).unwrap();
    let embedded = emb.forward(&tokens).unwrap();
    assert_eq!(embedded.shape, vec![8, 8]);
    let tb = block(8, 16, 2, 4);
    assert_eq!(tb.forward(&embedded).unwrap().shape, vec![8, 8]);

    // Sequential walks its layers and reports each.
    let seq = Sequential::new()
        .with(Box::new(lin))
        .with(Box::new(ActivationLayer::new(Activation::Tanh)));
    assert_eq!(seq.forward(&x).unwrap().shape, vec![2, 2]);
}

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
    assert!(crate::ops::mul(&x, &g).is_err());
    assert_eq!(x.rank(), 2);

    // Fitting a normalizer narrates per-column statistics, summarising wide inputs.
    let wide = Tensor::matrix(2, 10, (0..20).map(|v| v as f32).collect()).unwrap();
    let norm = crate::Normalizer::fit(&wide).unwrap();
    assert_eq!(norm.means.len(), 10);
    assert!(count("... (2 more columns)") >= 1);
}
