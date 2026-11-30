use super::*;

pub(in super::super) fn block(c: usize, h: usize, heads: usize, ctx: usize) -> TransformerBlock {
    TransformerBlock::new(
        ctx,
        heads,
        c,
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * h],
        vec![0.0; h],
        vec![0.1; h * c],
        vec![0.0; c],
    )
    .unwrap()
}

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
