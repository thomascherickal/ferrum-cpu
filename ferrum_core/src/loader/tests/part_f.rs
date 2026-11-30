use super::*;

#[test]
fn qat_model_reloads_bit_identically_from_int8_gguf() {
    let slm = trained_slm(true);
    let bytes = to_gguf(&slm.model, &slm.norm, &slm.meta, QPrec::Int8).unwrap();
    let g = parse(&bytes);
    assert_eq!(g.tensor("token_embd.weight").unwrap().ggml_type, GGML_Q8_0);
    assert_eq!(
        g.tensor("position_embd.weight").unwrap().ggml_type,
        GGML_F32
    );
    let (m2, n2, meta2) = from_gguf(&bytes).unwrap();
    let back = GenerativeSLM::new(m2, n2, meta2);
    let text = &gguf_corpus()[..1200]; // > context + 1 tokens, kept short for speed
    assert_eq!(slm.evaluate(text).unwrap(), back.evaluate(text).unwrap());
    assert_eq!(gguf_quant(&bytes).unwrap(), "int8");
}

#[test]
fn int4_and_ineligible_dims() {
    // embed 48 / hidden 80: no GGML row length is a multiple of 32.
    let (m, n, meta) = bpe_parts(48, 80, false);
    let bytes = to_gguf(&m, &n, &meta, QPrec::Int8).unwrap();
    let g = parse(&bytes);
    assert!(g.tensors.iter().all(|t| t.ggml_type == GGML_F32));
    assert_eq!(g.meta("general.file_type"), Some(&MetaValue::U32(0)));
    assert_eq!(gguf_quant(&bytes).unwrap(), "int8");
    let (m2, _, meta2) = from_gguf(&bytes).unwrap();
    assert_eq!(fwd(&m, &meta), fwd(&m2, &meta2));

    let (m, n, meta) = bpe_parts(64, 128, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::Int4).unwrap();
    let g = parse(&bytes);
    assert_eq!(
        g.tensor("blk.0.ffn_down.weight").unwrap().ggml_type,
        GGML_Q4_0
    );
    assert_eq!(
        g.tensor("position_embd.weight").unwrap().ggml_type,
        GGML_F32
    );
    assert_eq!(g.meta("general.file_type"), Some(&MetaValue::U32(2)));
    assert_eq!(gguf_quant(&bytes).unwrap(), "int4");
    let (m2, _, meta2) = from_gguf(&bytes).unwrap();
    let err = max_abs_diff(&fwd(&m, &meta), &fwd(&m2, &meta2));
    assert!(err < 0.1, "int4 forward drifted {err}");
}

/// The owning loaders parse the buffer in place and agree with the borrowing ones.
#[test]
fn owned_loaders_match_the_borrowing_ones() {
    let slm = trained_slm(false);
    let bytes = to_gguf(&slm.model, &slm.norm, &slm.meta, QPrec::F32).unwrap();
    let (m1, n1, meta1) = from_bytes(&bytes).unwrap();
    let (m2, n2, meta2) = from_vec(bytes.clone()).unwrap();
    assert_eq!((n1.means, n1.stds), (n2.means, n2.stds));
    assert_eq!(meta1.class_names, meta2.class_names);
    assert_eq!(
        to_gguf(
            &m1,
            &Normalizer {
                means: vec![],
                stds: vec![]
            },
            &meta1,
            QPrec::F32
        )
        .unwrap(),
        to_gguf(
            &m2,
            &Normalizer {
                means: vec![],
                stds: vec![]
            },
            &meta2,
            QPrec::F32
        )
        .unwrap()
    );
    assert!(load_err_of(from_gguf_vec(b"FINF\x05\x00\x00\x00".to_vec())).contains(FINF_HINT));
    assert!(from_vec(Vec::new()).is_err());
}
