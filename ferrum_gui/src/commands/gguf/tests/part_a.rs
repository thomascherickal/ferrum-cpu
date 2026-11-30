use super::*;

#[test]
fn gguf_sums_saturate_on_hostile_element_counts() {
    let mut b = ferrum_core::GgufBuilder::new();
    b.tensor("token_embd.weight", &[2], 0, vec![0; 8]);
    b.tensor("w", &[3], 0, vec![0; 12]);
    let mut g = Gguf::parse(b.into_bytes()).unwrap();
    assert_eq!(param_count(&g), 5);
    assert_eq!(gguf_resident_bytes(&g, None), 20);
    assert_eq!(gguf_resident_bytes(&g, Some(QKind::Int8)), 8 + 3);
    assert_eq!(gguf_resident_bytes(&g, Some(QKind::Int4)), 8 + 2);
    // Saturated dims (`parse` rejects them, but the sums must not rely
    // on that): no overflow panic, no wrap-around.
    for t in &mut g.tensors {
        t.dims = vec![u64::MAX, 8];
    }
    assert_eq!(param_count(&g), u64::MAX);
    for prec in [None, Some(QKind::Int8), Some(QKind::Int4)] {
        assert_eq!(gguf_resident_bytes(&g, prec), usize::MAX);
    }
}

#[test]
fn model_info_reports_gguf_format_and_rejects_other_files() {
    use ferrum_core::{GenerativeSLM, Rng};
    let dir = std::env::temp_dir().join(format!("ferrum_gui_info_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = "abc abc abc ".repeat(20);
    let slm =
        GenerativeSLM::train_transformer(&corpus, 4, 16, 2, 1, 32, 4, 0.01, 4, 0, &mut Rng::new(1))
            .unwrap();
    let model = dir.join("m.gguf");
    slm.save(model.to_str().unwrap()).unwrap();
    let info = model_info(model.to_str().unwrap().to_string()).unwrap();
    assert_eq!(info.format, "GGUF v3 (ferrum, int8)");
    assert!(info.bytes > 0);
    let junk = dir.join("junk.gguf");
    std::fs::write(&junk, b"FINF\x05\x00\x00\x00").unwrap();
    let err = model_info(junk.to_str().unwrap().to_string())
        .err()
        .expect("FINF junk must be rejected");
    assert!(err.contains("old Ferrum .bin (FINF) model"), "{err}");
    assert!(model_info("/nonexistent/m.gguf".into()).is_err());
}

#[test]
fn model_info_describes_tokenizer_files_and_checkpoints_and_points_imports_to_the_gguf_tab() {
    use ferrum_core::{ByteBpeTokenizer, GgufBuilder, MetaValue};
    let dir = std::env::temp_dir().join(format!("ferrum_gui_kinds_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |name: &str, bytes: &[u8]| {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().into_owned()
    };
    // A tokenizer file: its kind and the CLI's fields.
    let tok = ByteBpeTokenizer::byte_level();
    let info = model_info(at("tok.gguf", &tok.to_gguf_bytes())).unwrap();
    assert_eq!(info.format, "GGUF v3 (ferrum-tokenizer)");
    assert!(info.kind.contains("--tokenizer"), "{}", info.kind);
    assert_eq!(
        info.details,
        [
            ("Vocab".to_string(), tok.vocab_size().to_string()),
            ("Merges".to_string(), "0".to_string())
        ]
    );
    assert_eq!((info.layers, info.name.as_str()), (0, ""));
    // A fine-tune checkpoint header.
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String("ferrum-llama-checkpoint".into()),
    );
    let info = model_info(at("ft.flck", &b.into_bytes())).unwrap();
    assert!(info.kind.contains("run-gguf --resume"), "{}", info.kind);
    // An imported model is sent to the GGUF tab, not called invalid.
    let llama = crate::test_support::tiny_llama_gguf(8, 1, 2, 16, 32);
    let e = model_info(at("l.gguf", &llama)).err().unwrap();
    assert!(
        e.contains("imported 'llama'") && e.contains("GGUF tab"),
        "{e}"
    );
    // A damaged checkpoint (header only) reports the reader's error.
    let mut b = GgufBuilder::new();
    b.meta(
        "general.architecture",
        MetaValue::String("ferrum-checkpoint".into()),
    );
    assert!(model_info(at("bad.ckpt", &b.into_bytes())).is_err());
    let _ = std::fs::remove_dir_all(dir);
}
