use super::*;

#[test]
fn finf_input_gets_removed_format_hint() {
    assert!(load_err_of(from_gguf(b"FINF\x05\x00\x00\x00")).contains(FINF_HINT));
}

#[test]
fn rejects_foreign_and_truncated_gguf() {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    assert!(load_err(&b.into_bytes()).contains("not a Ferrum-loadable model"));
    assert!(load_err(&GgufBuilder::new().into_bytes()).contains("not a Ferrum-loadable model"));
    assert!(load_err_of(from_gguf(b"FINF\x05\x00\x00\x00")).contains(FINF_HINT));
    for prec in [QPrec::Int8, QPrec::F32] {
        let (m, n, meta) = bpe_parts(32, 64, true);
        let good = to_gguf(&m, &n, &meta, prec).unwrap();
        // Every cut point through the header, then a stride through the data.
        let cuts = (0..good.len()).filter(|&c| c < 16384 || c % 97 == 0);
        for cut in cuts {
            assert!(
                from_gguf(&good[..cut]).is_err(),
                "truncated at {cut} must error"
            );
        }
    }
}

/// Two tensors sharing bytes are rejected at parse time for both codecs
/// (the same file loads fine before the edit).
#[test]
fn from_gguf_rejects_overlapping_tensors() {
    let (m, n, meta) = bpe_parts(32, 64, true);
    let gpt2 = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let (model, norm, emeta) = make_embedding_bundle_big();
    let generic = to_gguf(&model, &norm, &emeta, QPrec::F32).unwrap();
    for (bytes, arch_name) in [(gpt2, "gpt2"), (generic, "ferrum")] {
        assert_eq!(arch(&bytes), arch_name);
        from_gguf(&bytes).unwrap();
        let mut bad = bytes.clone();
        crate::gguf::patch_tensor_offset(&mut bad, 1, 0); // onto tensor 0
        let e = load_err(&bad);
        assert!(e.contains("overlap"), "{arch_name}: {e}");
    }
}
