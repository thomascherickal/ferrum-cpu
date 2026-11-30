use super::*;

#[test]
fn quantized_roundtrip_is_smaller_and_close() {
    let (model, norm, meta) = make_bundle();
    let raw = Tensor::row(vec![5.1f32, 3.5, 1.4, 0.2]).unwrap();
    let before = model.forward(&norm.transform(&raw).unwrap()).unwrap();

    let full = to_bytes(&model, &norm, &meta).unwrap();
    let quant = to_bytes_quantized(&model, &norm, &meta).unwrap();
    // make_bundle's largest tensor is 32 values (< QUANT_MIN_LEN), so use
    // a bigger Linear to actually exercise the int8 path.
    let big = Linear::new(
        64,
        64,
        (0..64 * 64)
            .map(|i| (i as f32 * 0.37).sin() * 0.1)
            .collect(),
        vec![0.0; 64],
    )
    .unwrap();
    let big_model = Sequential::new().with(Box::new(big));
    let big_norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let big_full = to_bytes(&big_model, &big_norm, &meta).unwrap();
    let big_quant = to_bytes_quantized(&big_model, &big_norm, &meta).unwrap();
    let (quant_len, full_len) = (big_quant.len() as f32, big_full.len() as f32);
    assert!(
        quant_len < full_len * 0.35,
        "quantized {quant_len} not ≈4× smaller than {full_len}"
    );

    // Small model: everything stays f32 and the outputs match closely.
    assert!(quant.len() <= full.len() + model.len() * 8);
    let (m2, n2, _) = from_bytes(&quant).unwrap();
    let after = m2.forward(&n2.transform(&raw).unwrap()).unwrap();
    for (a, b) in before.data.iter().zip(&after.data) {
        assert!((a - b).abs() < 1e-6);
    }

    // Big model: int8 error is bounded by scale/2 per weight.
    let x = Tensor::row(vec![0.1f32; 64]).unwrap();
    let y_full = big_model.forward(&x).unwrap();
    let (m3, _, _) = from_bytes(&big_quant).unwrap();
    let y_quant = m3.forward(&x).unwrap();
    for (a, b) in y_full.data.iter().zip(&y_quant.data) {
        assert!((a - b).abs() < 0.05, "quantized output drifted: {a} vs {b}");
    }
}
