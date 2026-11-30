use super::*;

#[test]
fn tokenizer_file_without_state_falls_back_to_the_arrays() {
    let tok = trained_tok();
    let b = crate::ckpt::rewrite(
        &tok.to_gguf_bytes(),
        |m| drop(m.remove("tokenizer.ferrum.state")),
        None,
    );
    let back = ByteBpeTokenizer::from_gguf_bytes(&b).unwrap();
    assert_eq!(back.encode_state(), tok.encode_state());
    // Without state, broken arrays are rejected by the vocab parser.
    let broken = crate::ckpt::rewrite(
        &b,
        |m| {
            if let Some(crate::gguf::MetaValue::Array(a)) = m.get_mut("tokenizer.ggml.merges") {
                a[0] = crate::gguf::MetaValue::String("zz zz".into());
            }
        },
        None,
    );
    assert!(ByteBpeTokenizer::from_gguf_bytes(&broken).is_err());
}

/// A tokenizer file normally has no tensors; one that carries two
/// overlapping ones is rejected by the shared GGUF extent check.
#[test]
fn tokenizer_file_rejects_overlapping_tensors() {
    let good = trained_tok().to_gguf_bytes();
    let mut b = GgufBuilder::new();
    for (k, v) in &crate::gguf::Gguf::parse(good).unwrap().metadata {
        b.meta(k, v.clone());
    }
    b.tensor("a", &[8], crate::gguf::GGML_F32, vec![0; 32]);
    b.tensor("b", &[8], crate::gguf::GGML_F32, vec![0; 32]);
    let mut bytes = b.into_bytes();
    ByteBpeTokenizer::from_gguf_bytes(&bytes).unwrap(); // control
    crate::gguf::patch_tensor_offset(&mut bytes, 1, 16);
    let e = ByteBpeTokenizer::from_gguf_bytes(&bytes).err().unwrap();
    assert!(e.to_string().contains("overlap"), "{e}");
}
