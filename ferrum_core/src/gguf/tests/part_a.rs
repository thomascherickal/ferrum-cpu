use super::*;

#[test]
fn parses_header_metadata_and_directory() {
    let (bytes, _, _, _) = synth_gguf();
    let g = Gguf::parse(bytes).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.architecture(), Some("ferrum-test"));
    assert_eq!(g.tensors.len(), 3);
    assert!(g.tensor("t_f32").is_some());
    assert_eq!(g.tensor("t_q8").unwrap().ggml_type, GGML_Q8_0);
    assert_eq!(g.tensor("t_q4").unwrap().num_elements(), QK);
}

#[test]
fn array_views_borrow_or_copy_by_representation() {
    use crate::gguf::NumArray;
    let nums = |a: NumArray| MetaValue::Nums(a);
    let (i, f, u, b) = (
        nums(NumArray::I32(vec![-1, 2])),
        nums(NumArray::F32(vec![0.5])),
        nums(NumArray::U32(vec![7, 8, 9])),
        nums(NumArray::U8(vec![1])),
    );
    assert_eq!(i.as_i32_slice(), Some(&[-1, 2][..]));
    assert_eq!(f.as_f32_slice(), Some(&[0.5][..]));
    assert_eq!(u.as_u32_slice(), Some(&[7, 8, 9][..]));
    assert_eq!(b.as_u8_slice(), Some(&[1][..]));
    // Only the matching element type is borrowed.
    assert!(i.as_f32_slice().is_none() && f.as_i32_slice().is_none());
    assert!(u.as_u8_slice().is_none() && b.as_u32_slice().is_none());
    // Length and element access work on both representations.
    assert_eq!(
        (u.array_len(), u.array_get(1)),
        (Some(3), Some(MetaValue::U32(8)))
    );
    assert_eq!(u.array_get(3), None);
    let strings = MetaValue::Array(vec![MetaValue::String("a".into())]);
    assert_eq!(
        (strings.array_len(), strings.array_get(0)),
        (Some(1), Some(MetaValue::String("a".into())))
    );
    assert!(MetaValue::U32(1).array_len().is_none() && MetaValue::U32(1).array_get(0).is_none());
    assert!(strings.as_i32_slice().is_none());
}

#[test]
fn rejects_bad_magic_and_version() {
    assert!(Gguf::parse(vec![0, 1, 2, 3, 4, 5, 6, 7]).is_err());
    let (mut bytes, _, _, _) = synth_gguf();
    bytes[4] = 99; // version byte
    assert!(Gguf::parse(bytes).is_err());
}

#[test]
fn unsupported_architecture_is_rejected_clearly() {
    let (bytes, _, _, _) = synth_gguf();
    let g = Gguf::parse(bytes).unwrap();
    // "ferrum-test" is neither llama nor qwen2.
    let e = g.load_llama(QKind::Int8).err().expect("must be rejected");
    assert!(matches!(e, InferError::Format(_)), "{e}");
}

#[test]
fn streamed_open_matches_in_memory_parse() {
    let bytes = synth_llama();
    let path = std::env::temp_dir().join(format!("ferrum_gguf_stream_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();

    let mem = Gguf::parse(bytes).unwrap();
    let streamed = Gguf::open(path.to_str().unwrap()).unwrap();
    assert_eq!(streamed.tensors.len(), mem.tensors.len());
    assert_eq!(streamed.architecture(), Some("llama"));

    // A tensor dequantizes identically whether held in memory or streamed.
    let tm = mem.tensor("token_embd.weight").unwrap().clone();
    let ts = streamed.tensor("token_embd.weight").unwrap().clone();
    assert_eq!(
        mem.dequantize(&tm).unwrap(),
        streamed.dequantize(&ts).unwrap()
    );

    // And a full model loads through the streamed path.
    let model = streamed.load_llama(QKind::Int8).unwrap();
    assert_eq!(model.cfg.vocab_size, 10);
    assert!(model
        .forward_tokens(&[1, 2, 3])
        .unwrap()
        .data
        .iter()
        .all(|v| v.is_finite()));
    let _ = std::fs::remove_file(&path);
}
