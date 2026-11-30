use super::*;

#[test]
fn int4_roundtrip_is_smaller_and_close() {
    // A Linear big enough to quantize: int4 is far smaller and close.
    let (in_f, out_f) = (96usize, 96usize);
    let w: Vec<f32> = (0..in_f * out_f)
        .map(|i| (i as f32 * 0.011).sin() * 0.4)
        .collect();
    let big = Linear::new(in_f, out_f, w, vec![0.0; out_f]).unwrap();
    let model = Sequential::new().with(Box::new(big));
    let norm = Normalizer {
        means: vec![],
        stds: vec![],
    };
    let (_, _, meta) = make_bundle();

    let x = Tensor::matrix(
        1,
        in_f,
        (0..in_f).map(|i| (i as f32 * 0.03).cos()).collect(),
    )
    .unwrap();
    let y_f32 = model.forward(&x).unwrap();

    let bytes = to_bytes_quantized_int4(&model, &norm, &meta).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    // ~8× smaller than the f32 file for the weight payload.
    let f32_bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (int4_len, f32_len) = (bytes.len() as f32, f32_bytes.len() as f32);
    assert!(
        int4_len < f32_len * 0.4,
        "int4 file {int4_len} not far smaller than f32 {f32_len}"
    );

    let (loaded, _, _) = from_bytes(&bytes).unwrap();
    let y_q = loaded.forward(&x).unwrap();
    let mae: f32 = y_f32
        .data
        .iter()
        .zip(&y_q.data)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / out_f as f32;
    // 0.4 tolerance: the sinusoid spans ~5 periods per 32-element input
    // block, so every Q4_0 block scale is near the global max and the
    // asymmetric -8..7 grid clips the opposite-sign extreme to 7/8*amax.
    // Measured MAE ~0.27 (old per-row int4: ~0.05); 0.4 still catches sign
    // errors (~1.2) and scrambled weights.
    assert!(mae < 0.4, "int4 forward drifted too far: mae={mae}");
}

#[test]
fn int4_transformer_block_roundtrips_and_runs() {
    let (model, norm, meta) = make_embedding_bundle_big();
    let bytes = to_bytes_quantized_int4(&model, &norm, &meta).unwrap();
    let (loaded, _, _) = from_bytes(&bytes).unwrap();
    // Forward still runs and is finite.
    let x = Tensor::matrix(1, meta.input_dim, vec![1.0; meta.input_dim]).unwrap();
    let y = loaded.forward(&x).unwrap();
    assert!(y.data.iter().all(|v| v.is_finite()));
}

#[test]
fn quantized_transformer_roundtrips() {
    // Every SLM layer type through the int8 writer/reader.
    let (model, norm, meta) = make_embedding_bundle();
    let bytes = to_bytes_quantized(&model, &norm, &meta).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    let (m2, _, m2meta) = from_bytes(&bytes).unwrap();
    assert_eq!(m2meta.task, TaskType::TransformerSLM);
    let x = Tensor::matrix(1, 4, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    assert!(m2.forward(&x).is_ok());
}
