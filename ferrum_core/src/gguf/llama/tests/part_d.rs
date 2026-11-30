use super::*;

#[test]
fn load_llama_errors_on_missing_metadata_and_tensors() {
    // arch=llama but no shape metadata and no tensors.
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 0); // 0 tensors
    put_u64(&mut bytes, 1); // 1 metadata kv
    kv_str(&mut bytes, "general.architecture", "llama");
    // Pad to the alignment boundary so the (empty) data section starts in-bounds.
    let pad = align_up(bytes.len(), DEFAULT_ALIGNMENT as usize) - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    let g = Gguf::parse(bytes).unwrap();
    assert!(
        g.load_llama(QKind::Int8).is_err(),
        "missing embedding_length must error"
    );
}

#[test]
fn load_llama_f32_precision_skips_requantization() {
    // prec = None keeps weights f32 (no second quantization on import).
    let g = Gguf::parse(synth_llama()).unwrap();
    let model = g.load_llama_prec(None).unwrap();
    let logits = model.forward_tokens(&[1, 2, 3]).unwrap();
    assert_eq!(logits.shape, vec![3, model.cfg.vocab_size]);
    assert!(logits.data.iter().all(|v| v.is_finite()));
}

#[test]
fn zero_size_embedding_attack_is_rejected_at_parse() {
    // Finding 1: token_embd [0, 2^40] with no data used to pass the size
    // check (0 == 0) and then size a 4 TiB tied LM head by its vocab.
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    for (k, v) in [
        ("embedding_length", 0),
        ("block_count", 0),
        ("attention.head_count", 1),
        ("feed_forward_length", 1),
    ] {
        b.meta(&format!("llama.{k}"), MetaValue::U32(v));
    }
    b.tensor("token_embd.weight", &[0, 1 << 40], GGML_F32, vec![]);
    b.tensor("output_norm.weight", &[0], GGML_F32, vec![]);
    let (p, o) = parse_and_open(&b.into_bytes());
    for e in [p.err().unwrap(), o.err().unwrap()] {
        assert!(e.to_string().contains("only a 1-D [0]"), "{e}");
    }
    // linear_from's zero-size [0, 2^40] weight: same rejection.
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.tensor("w", &[0, 1 << 40], GGML_F32, vec![]);
    assert!(Gguf::parse(b.into_bytes()).is_err());
}

#[test]
fn huge_block_count_is_bounded_by_the_tensor_count() {
    // Finding 3: block_count = 2^40 (U64) with one tiny valid tensor used
    // to abort in Vec::with_capacity.
    let g = llama_file(
        &[
            ("embedding_length", 1),
            ("attention.head_count", 1),
            ("feed_forward_length", 1),
        ],
        &[("block_count", 1 << 40)],
        &[("token_embd.weight", &[1, 1])],
    );
    llama_err(&g, "block_count");
}
