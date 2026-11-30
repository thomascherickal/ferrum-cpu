use super::*;

#[test]
fn export_roundtrips_at_multiple_quants() {
    let g0 = Gguf::parse(tiny_llama()).unwrap();
    let model = g0.load_llama_prec(None).unwrap();
    let source_logits = model.forward_tokens(&[1usize, 3, 5]).unwrap().data;
    // Small dims fall back to F16 for k-quants; that is fine — the file must
    // still re-open and re-load as a runnable model at every requested level.
    for q in [
        GgufQuant::F32,
        GgufQuant::F16,
        GgufQuant::Q8_0,
        GgufQuant::Q4_0,
        GgufQuant::Q4K,
    ] {
        let bytes = ferrum_core::llama_gguf_bytes(&model, &g0, q).unwrap();
        let g1 = Gguf::parse(bytes).unwrap();
        assert_eq!(g1.architecture(), Some("llama"));
        let m2 = g1.load_llama_prec(None).unwrap();
        let logits = m2.forward_tokens(&[1usize, 3, 5]).unwrap();
        assert!(
            logits.data.iter().all(|v| v.is_finite()),
            "non-finite logits for {q:?}"
        );
        // F32 export is lossless: the reloaded model's logits must be
        // bit-identical to the source model's, not just finite.
        if q == GgufQuant::F32 {
            assert_eq!(
                logits.data, source_logits,
                "F32 export must be bit-identical to the source model"
            );
        }
    }
}
