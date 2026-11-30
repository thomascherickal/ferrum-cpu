use super::*;

// Positive-path counterpart to the gating in `add_linear` (Task 11 review,
// Fix 1/2): `tiny_llama_gguf_bytes` never carries a `*.bias` tensor, so
// without this test the bias-emission branch is only ever exercised as
// `false`. This fixture adds deterministic q/k/v biases and checks both
// that they round-trip and that no other stem ever emits one.
#[test]
fn write_llama_gguf_roundtrips_qkv_biases() {
    use crate::gguf::Gguf;

    // Mirrors the (dim, n_layers, n_heads, head_dim) fixed inside
    // `tiny_llama_gguf_bytes_ex`: dim=8, n_heads=2 → head_dim=4, so the q/k/v
    // output dim (n_heads*head_dim) is 8.
    let n_layers = 2usize;
    let qkv_dim = 8usize;

    let mut g0 = Gguf::parse(tiny_llama_gguf_bytes_ex(true)).unwrap();
    let model = g0.load_llama_prec(None).unwrap();

    // Re-arm the writer-gate regression guard: plant a fake directory entry
    // for a non-qkv bias in the *source* (the reader rejects real ones at
    // load time, so the model above is clean — but the writer's
    // `can_have_bias` gate must refuse the emission even when
    // `source.tensor(&bname)` is `Some`). The offset is never read: the
    // writer takes bias values from the model, not the source bytes.
    g0.tensors.push(crate::gguf::TensorInfo {
        name: "blk.0.attn_output.bias".into(),
        dims: vec![8],
        ggml_type: crate::gguf::GGML_F32,
        offset: 0,
    });

    let out = llama_gguf_bytes(&model, &g0, GgufQuant::F32).unwrap();
    let g1 = Gguf::parse(out).unwrap();

    // (a) q/k/v biases are present and match the source values exactly
    // (F32 in, F32 out — lossless).
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        for (stem, seed) in [
            ("attn_q", 300 + i),
            ("attn_k", 310 + i),
            ("attn_v", 320 + i),
        ] {
            let name = format!("{p}.{stem}.bias");
            let expected = det_fill(seed, qkv_dim);
            let t = g1.tensor(&name).expect(&name);
            let got = g1.dequantize(t).unwrap();
            assert_eq!(got.len(), expected.len(), "{name}: length mismatch");
            for (g, e) in got.iter().zip(&expected) {
                assert!((g - e).abs() < 1e-6, "{name}: got {g}, want {e}");
            }
        }
    }

    // (b) non-qkv stems never emit a bias, even though every Linear (incl.
    // attn_output/ffn_*) carries a zero-filled in-memory `bias` vector.
    assert!(g1.tensor("blk.0.attn_output.bias").is_none());
    assert!(g1.tensor("blk.0.ffn_gate.bias").is_none());
    assert!(g1.tensor("blk.0.ffn_up.bias").is_none());
    assert!(g1.tensor("blk.0.ffn_down.bias").is_none());
    assert!(g1.tensor("blk.1.attn_output.bias").is_none());
}

#[test]
fn export_of_a_bias_free_finetune_equals_the_resumed_model() {
    finetune_export_equals_resume(false, false);
}

#[test]
fn export_of_a_finetune_with_real_qkv_biases_equals_the_resumed_model() {
    finetune_export_equals_resume(true, false);
}

/// A tied-embedding source (no `output.weight`) keeps its head tied while
/// training, so the export (which cannot write a separate head) is lossless.
#[test]
fn export_of_a_tied_embedding_finetune_equals_the_resumed_model() {
    finetune_export_equals_resume(false, true);
    finetune_export_equals_resume(true, true);
}
