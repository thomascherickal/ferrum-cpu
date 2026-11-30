use super::*;

#[test]
fn write_llama_gguf_f32_roundtrip_is_exact() {
    use crate::gguf::Gguf;

    let g0 = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = g0.load_llama_prec(None).unwrap();

    let out = llama_gguf_bytes(&model, &g0, GgufQuant::F32).unwrap();
    let g1 = Gguf::parse(out).unwrap();
    let model2 = g1.load_llama_prec(None).unwrap();

    // Same logits for a fixed token sequence (F32 → bit-exact weights).
    let toks = [1usize, 5, 2, 7];
    let l0 = model.forward_tokens(&toks).unwrap();
    let l1 = model2.forward_tokens(&toks).unwrap();
    assert_eq!(l0.data, l1.data);
}

/// A Llama 3.x-style file (rope_freqs.weight + linear scaling metadata) exports as the
/// same model: the factors tensor and the scaling keys come back, the logits are equal.
#[test]
fn rope_scaling_round_trips_through_export() {
    use crate::llm::RopeScaling;
    let mut g0 = Gguf::parse(tiny_llama_gguf_bytes()).unwrap(); // head_dim 4
    g0.metadata.insert(
        "llama.rope.scaling.type".into(),
        MetaValue::String("linear".into()),
    );
    g0.metadata
        .insert("llama.rope.scaling.factor".into(), MetaValue::F32(2.0));
    let mut model = g0.load_llama_prec(None).unwrap();
    let scaling = RopeScaling {
        freq_factors: vec![1.0, 4.0],
        linear_factor: 2.0,
    };
    model.set_rope_scaling(scaling.clone()).unwrap();
    // The scaled source as a real file: its export carries the tensor, reload it.
    let first = llama_gguf_bytes(&model, &g0, GgufQuant::F32).unwrap();
    let src = Gguf::parse(first.clone()).unwrap();
    let t = src
        .tensor("rope_freqs.weight")
        .expect("rope_freqs.weight written");
    assert_eq!(
        (t.dims.clone(), t.ggml_type),
        (vec![2], crate::gguf::GGML_F32)
    );
    assert_eq!(src.tensors.len(), g0.tensors.len() + 1);
    let m1 = src.load_llama_prec(None).unwrap();
    assert_eq!(m1.cfg.rope_scaling, scaling);
    // Re-export of the loaded file: byte-identical, same logits.
    let out = llama_gguf_bytes(&m1, &src, GgufQuant::F32).unwrap();
    assert_eq!(out, first);
    let g2 = Gguf::parse(out).unwrap();
    for k in ["llama.rope.scaling.type", "llama.rope.scaling.factor"] {
        assert_eq!(g2.meta(k), src.meta(k), "{k}");
    }
    let m2 = g2.load_llama_prec(None).unwrap();
    assert_eq!(m2.cfg.rope_scaling, scaling);
    let toks = [1usize, 5, 2, 7, 3, 9];
    let want = model.forward_tokens(&toks).unwrap().data;
    assert_eq!(want, m1.forward_tokens(&toks).unwrap().data);
    assert_eq!(want, m2.forward_tokens(&toks).unwrap().data);
    // A file without scaling writes no factors tensor.
    let plain = g0.load_llama_prec(None).unwrap();
    let g3 = Gguf::parse(llama_gguf_bytes(&plain, &g0, GgufQuant::F32).unwrap()).unwrap();
    assert!(g3.tensor("rope_freqs.weight").is_none());
}

#[test]
fn write_llama_gguf_preserves_tokenizer_metadata() {
    use crate::gguf::Gguf;
    let g0 = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = g0.load_llama_prec(None).unwrap();
    let out = llama_gguf_bytes(&model, &g0, GgufQuant::Q8_0).unwrap();
    let g1 = Gguf::parse(out).unwrap();
    assert_eq!(
        g1.meta("tokenizer.ggml.model").unwrap().as_str(),
        Some("gpt2")
    );
    assert_eq!(
        g0.meta("tokenizer.ggml.tokens"),
        g1.meta("tokenizer.ggml.tokens")
    );
}
