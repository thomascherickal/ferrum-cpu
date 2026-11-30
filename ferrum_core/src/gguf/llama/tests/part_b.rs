use super::*;

#[test]
fn linear_from_applies_transpose_so_y_equals_w_times_x() {
    // A single GGUF weight [n_out, n_in]; the imported Ferrum Linear must
    // compute y = W·x (so the transpose is right). int8 keeps error tiny.
    let (n_in, n_out) = (4usize, 3usize);
    // GGUF row-major [n_out, n_in].
    let w_gguf: Vec<f32> = (0..n_out * n_in).map(|i| (i as f32 * 0.1) - 0.5).collect();
    let mut t = TBuf::new();
    t.add("w", &[n_in as u64, n_out as u64], &w_gguf);
    let mut meta = Vec::new();
    kv_str(&mut meta, "general.architecture", "llama");
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 1);
    put_u64(&mut bytes, 1);
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&t.infos);
    let pad = align_up(bytes.len(), DEFAULT_ALIGNMENT as usize) - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    bytes.extend_from_slice(&t.data);

    let g = Gguf::parse(bytes).unwrap();
    let lin = g
        .linear_from("w", None, Some(QKind::Int8), n_in, n_out)
        .unwrap();
    use crate::layer::Layer;
    let x = vec![0.3f32, -0.7, 0.2, 0.9];
    let y = lin
        .forward(&crate::tensor::Tensor::matrix(1, n_in, x.clone()).unwrap())
        .unwrap();
    // Reference y[o] = Σ_i w_gguf[o*n_in + i] · x[i].
    for o in 0..n_out {
        let want: f32 = (0..n_in).map(|i| w_gguf[o * n_in + i] * x[i]).sum();
        let got = y.data[o];
        assert!((got - want).abs() < 0.05, "y[{o}]={got} want {want}");
    }
}

#[test]
fn loads_tied_embedding_llama() {
    // No output.weight → the LM head is tied to the token embedding.
    let g = Gguf::parse(synth_llama_cfg("llama", false, false)).unwrap();
    assert!(g.tensor("output.weight").is_none());
    let model = g.load_llama(QKind::Int8).unwrap();
    let logits = model.forward_tokens(&[1, 2, 3]).unwrap();
    assert_eq!(logits.shape, vec![3, model.cfg.vocab_size]);
    assert!(logits.data.iter().all(|v| v.is_finite()));
}

#[test]
fn loads_qwen2_with_attention_biases() {
    let g = Gguf::parse(synth_llama_cfg("qwen2", true, true)).unwrap();
    assert_eq!(g.architecture(), Some("qwen2"));
    let model = g.load_llama(QKind::Int4).unwrap();
    let logits = model.forward_tokens(&[0, 5, 9]).unwrap();
    assert!(logits.data.iter().all(|v| v.is_finite()));
}

#[test]
fn qwen2_uses_neox_rope_and_llama_uses_norm() {
    // llama.cpp: LLM_ARCH_QWEN2 -> LLAMA_ROPE_TYPE_NEOX, LLM_ARCH_LLAMA -> NORM.
    let q = Gguf::parse(synth_llama_cfg("qwen2", false, false)).unwrap();
    let l = Gguf::parse(synth_llama_cfg("llama", false, false)).unwrap();
    let (mq, ml) = (
        q.load_llama(QKind::Int8).unwrap(),
        l.load_llama(QKind::Int8).unwrap(),
    );
    assert_eq!(mq.cfg.rope_type, RopeType::Neox);
    assert_eq!(ml.cfg.rope_type, RopeType::Norm);
    // and the attention actually rotates that way: same weights, different logits
    let (a, b) = (
        mq.forward_tokens(&[0, 5, 9]).unwrap(),
        ml.forward_tokens(&[0, 5, 9]).unwrap(),
    );
    assert_ne!(a.data, b.data);
}
