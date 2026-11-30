use super::*;

#[test]
/// Tensor names, shapes and types in llama.cpp's gpt2 order.
fn gpt2_tensor_layout_matches_llama_cpp() {
    for tie in [true, false] {
        let (m, n, meta) = bpe_parts(64, 128, tie);
        let bytes = to_gguf(&m, &n, &meta, QPrec::Int8).unwrap();
        let g = parse(&bytes);
        let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state).unwrap();
        let (v, d, ctx, ff) = (tok.vocab_size() as u64, 64u64, 8u64, 128u64);
        let mut want: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![d, v], GGML_Q8_0),
            ("position_embd.weight".into(), vec![d, ctx], GGML_F32),
        ];
        for i in 0..2 {
            let b = |x: &str| format!("blk.{i}.{x}");
            want.extend([
                (b("attn_norm.weight"), vec![d], GGML_F32),
                (b("attn_norm.bias"), vec![d], GGML_F32),
                (b("attn_qkv.weight"), vec![d, 3 * d], GGML_Q8_0),
                (b("attn_qkv.bias"), vec![3 * d], GGML_F32),
                (b("attn_output.weight"), vec![d, d], GGML_Q8_0),
                (b("attn_output.bias"), vec![d], GGML_F32),
                (b("ffn_norm.weight"), vec![d], GGML_F32),
                (b("ffn_norm.bias"), vec![d], GGML_F32),
                (b("ffn_up.weight"), vec![d, ff], GGML_Q8_0),
                (b("ffn_up.bias"), vec![ff], GGML_F32),
                (b("ffn_down.weight"), vec![ff, d], GGML_Q8_0),
                (b("ffn_down.bias"), vec![d], GGML_F32),
            ]);
        }
        want.push(("output_norm.weight".into(), vec![d], GGML_F32));
        want.push(("output_norm.bias".into(), vec![d], GGML_F32));
        if !tie {
            want.push(("output.weight".into(), vec![d, v], GGML_Q8_0));
        }
        let got: Vec<(String, Vec<u64>, u32)> = g
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.dims.clone(), t.ggml_type))
            .collect();
        assert_eq!(got, want, "tie={tie}");
    }
}

#[test]
/// attn_qkv holds the transposed q/k/v projections, and an f32 file reloads exactly.
fn gpt2_qkv_rows_and_f32_round_trip() {
    for tie in [true, false] {
        let (m, n, meta) = bpe_parts(64, 128, tie);
        let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state).unwrap();
        let (v, d) = (tok.vocab_size() as u64, 64u64);
        // Q|K|V rows of attn_qkv are the transposed q/k/v projections.
        let f32_bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
        let gf = parse(&f32_bytes);
        let qkv = gf
            .dequantize(gf.tensor("blk.1.attn_qkv.weight").unwrap())
            .unwrap();
        let tb = m.layers()[2]
            .as_any()
            .downcast_ref::<TransformerBlock>()
            .unwrap();
        let dd = 64 * 64;
        for (j, p) in [&tb.q_proj, &tb.k_proj, &tb.v_proj].iter().enumerate() {
            let t = crate::gguf::transpose_2d(&p.weight.data, 64, 64);
            assert_eq!(&qkv[j * dd..(j + 1) * dd], &t[..]);
        }
        let (m2, _, meta2) = from_gguf(&f32_bytes).unwrap();
        assert_eq!(fwd(&m, &meta), fwd(&m2, &meta2), "f32 exact, tie={tie}");
        // The reloaded head is bias-free, so the parameter count survives;
        // a tied file omits `output.weight`, so its head is not counted
        // again (the fixture `m` carries an untied head Linear).
        let shared = if tie { (v * d) as usize } else { 0 };
        assert_eq!(m2.num_params(), m.num_params() - shared, "tie={tie}");
    }
}
