use super::*;

#[test]
fn roundtrip_preserves_outputs() {
    let (model, norm, meta) = make_bundle();
    let raw = Tensor::row(vec![5.1f32, 3.5, 1.4, 0.2]).unwrap();
    let before = model.forward(&norm.transform(&raw).unwrap()).unwrap();
    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (m2, n2, _) = from_bytes(&bytes).unwrap();
    let after = m2.forward(&n2.transform(&raw).unwrap()).unwrap();
    for (a, b) in before.data.iter().zip(&after.data) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn save_and_load_use_gguf_files() {
    let (model, norm, meta) = make_bundle();
    let dir = std::env::temp_dir();
    let path = |n: &str| {
        dir.join(format!("ferrum_loader_{n}_{}.gguf", std::process::id()))
            .to_str()
            .unwrap()
            .to_string()
    };
    type Save = fn(&Sequential, &Normalizer, &ModelMetadata, &str) -> Result<()>;
    let saves: [(&str, Save, &str); 3] = [
        ("f32", save, "f32"),
        ("i8", save_quantized, "int8"),
        ("i4", save_quantized_int4, "int4"),
    ];
    for (name, f, quant) in saves {
        let p = path(name);
        f(&model, &norm, &meta, &p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(&bytes[..4], b"GGUF");
        assert_eq!(gguf_quant(&bytes).unwrap(), quant);
        let (m2, _, meta2) = load(&p).unwrap();
        assert_eq!(m2.len(), model.len());
        assert_eq!(meta2.class_names, meta.class_names);
        std::fs::remove_file(&p).unwrap();
    }
    assert!(matches!(load(&path("missing")), Err(InferError::Io(_))));
    assert!(save(&model, &norm, &meta, "/nonexistent-dir/x.gguf").is_err());
}

#[test]
fn metadata_survives_roundtrip() {
    let (model, norm, meta) = make_bundle();
    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (_, _, m2) = from_bytes(&bytes).unwrap();
    assert_eq!(m2.task, TaskType::Classification);
    assert_eq!(m2.class_names, vec!["X", "Y", "Z"]);
    assert_eq!(m2.feature_names, vec!["a", "b", "c", "d"]);
}

#[test]
fn embedding_bundle_roundtrips() {
    let (model, norm, meta) = make_embedding_bundle();
    let bytes = to_bytes(&model, &norm, &meta).unwrap();
    let (m2, _, m2meta) = from_bytes(&bytes).unwrap();
    assert_eq!(m2meta.task, TaskType::TransformerSLM);
    assert_eq!(m2meta.class_names, vec!["a", "b", "c", "d", "e"]);
    // Forward should still work
    let x = Tensor::matrix(1, 4, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    assert!(m2.forward(&x).is_ok());
}
