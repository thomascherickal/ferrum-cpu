use super::*;

// Regression guard (Task 11 final review, Fix 1): a source GGUF that
// declares a non-default `general.alignment` must not have that value
// carried into the export. The builder always packs tensor data at
// `DEFAULT_ALIGNMENT` (32) regardless of what the source claimed, so a
// stale alignment in the output metadata would make the reader compute
// every tensor offset from the wrong base — silent corruption.
#[test]
fn write_llama_gguf_strips_source_alignment() {
    let mut g0 = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = g0.load_llama_prec(None).unwrap();
    // Simulate a source that declared a non-default alignment (metadata is a pub BTreeMap).
    g0.metadata
        .insert("general.alignment".into(), MetaValue::U32(64));
    let out = llama_gguf_bytes(&model, &g0, GgufQuant::F32).unwrap();
    let g1 = Gguf::parse(out).unwrap();
    // The stale alignment must NOT be propagated (this is the reliable regression guard).
    assert!(g1.meta("general.alignment").is_none());
    // And the model still round-trips exactly.
    let m2 = g1.load_llama_prec(None).unwrap();
    assert_eq!(
        model.forward_tokens(&[1usize, 2, 3]).unwrap().data,
        m2.forward_tokens(&[1usize, 2, 3]).unwrap().data
    );
}

// The reader loads biases only for q/k/v; a file carrying one on any other
// projection (or the LM head) must be rejected loudly at load time, never
// run silently without it. The planted directory entry is enough — the
// check fires on presence, before any tensor bytes are read.
#[test]
fn load_llama_rejects_non_qkv_biases() {
    for name in ["blk.0.ffn_up.bias", "blk.1.attn_output.bias", "output.bias"] {
        let mut g = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
        g.tensors.push(crate::gguf::TensorInfo {
            name: name.into(),
            dims: vec![8],
            ggml_type: crate::gguf::GGML_F32,
            offset: 0,
        });
        let e = g
            .load_llama_prec(None)
            .err()
            .expect("load must reject a stray bias");
        let msg = e.to_string();
        assert!(msg.contains(name), "error should name '{name}': {msg}");
    }
}

// End-to-end k-quant export: at dim 256 every projection's block axis is a
// QK_K multiple, so no F16 fallback occurs — the output must actually
// contain Q4_K tensors, carry the k-quant file-type hint, and reload as a
// runnable model. (The tiny dim-8 fixture always falls back, so without
// this test k-quants were only covered at the encoder level.)
#[test]
fn write_llama_gguf_emits_kquant_at_dim_256() {
    use crate::gguf::GGML_Q4_K;
    let g0 = Gguf::parse(build_tiny_llama(256, 1, false)).unwrap();
    let model = g0.load_llama_prec(None).unwrap();
    let out = llama_gguf_bytes(&model, &g0, GgufQuant::Q4K).unwrap();
    let g1 = Gguf::parse(out).unwrap();
    let t = g1.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(t.ggml_type, GGML_Q4_K, "attn_q should be Q4_K, no fallback");
    assert_eq!(
        g1.meta("general.file_type").and_then(|v| v.as_usize()),
        Some(15), // MOSTLY_Q4_K_M — the requested type was actually used
    );
    let m2 = g1.load_llama_prec(None).unwrap();
    let logits = m2.forward_tokens(&[1usize, 3, 5]).unwrap();
    assert!(logits.data.iter().all(|v| v.is_finite()));
}

#[test]
fn export_rejects_other_architectures_and_a_missing_architecture() {
    let mut src = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = src.load_llama_prec(None).unwrap();
    src.metadata.insert(
        "general.architecture".into(),
        MetaValue::String("mamba".into()),
    );
    let e = llama_gguf_bytes(&model, &src, GgufQuant::F32).unwrap_err();
    assert!(e.to_string().contains("llama/qwen2 only"), "{e}");
    src.metadata.remove("general.architecture");
    let e = llama_gguf_bytes(&model, &src, GgufQuant::F32).unwrap_err();
    assert!(
        e.to_string().contains("missing general.architecture"),
        "{e}"
    );
}

#[test]
fn a_tied_head_source_exports_without_an_output_tensor() {
    let mut src = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = src.load_llama_prec(None).unwrap();
    src.tensors.retain(|t| t.name != "output.weight");
    let out = Gguf::parse(llama_gguf_bytes(&model, &src, GgufQuant::F32).unwrap()).unwrap();
    assert!(out.tensor("output.weight").is_none());
    assert!(out.tensor("token_embd.weight").is_some());
}
