use super::*;

#[test]
fn saves_are_atomic_byte_identical_and_a_failed_save_keeps_the_old_file() {
    let slm = tiny_bpe_slm();
    let dir = std::env::temp_dir().join(format!("ferrum_persist_atomic_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    type Save = fn(&GenerativeSLM, &str) -> crate::error::Result<()>;
    type Bytes = fn(&GenerativeSLM) -> crate::error::Result<Vec<u8>>;
    let cases: [(&str, Save, Bytes); 3] = [
        ("q8", GenerativeSLM::save, GenerativeSLM::to_bytes_quantized),
        (
            "q4",
            GenerativeSLM::save_int4,
            GenerativeSLM::to_bytes_quantized_int4,
        ),
        ("f32", GenerativeSLM::save_f32, GenerativeSLM::to_bytes),
    ];
    for (name, save, bytes) in cases {
        let p = dir.join(format!("{name}.gguf"));
        let p = p.to_str().unwrap();
        std::fs::write(p, b"previous model").unwrap();
        // A directory squatting on the temp name makes the save fail midway.
        std::fs::create_dir(format!("{p}.tmp")).unwrap();
        assert!(save(&slm, p).is_err(), "{name}");
        assert_eq!(
            std::fs::read(p).unwrap(),
            b"previous model",
            "{name}: old file damaged"
        );
        std::fs::remove_dir(format!("{p}.tmp")).unwrap();
        // A good save writes exactly the serialized bytes and leaves no temp file.
        save(&slm, p).unwrap();
        assert_eq!(std::fs::read(p).unwrap(), bytes(&slm).unwrap(), "{name}");
        assert!(
            !std::path::Path::new(&format!("{p}.tmp")).exists(),
            "{name}"
        );
        let p_nested = dir.join("nested/subdir/m.gguf");
        let p_nested_str = p_nested.to_str().unwrap();
        save(&slm, p_nested_str).unwrap();
        let _ = std::fs::remove_file(&p_nested);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_or_train_trains_first_then_loads() {
    let dir = std::env::temp_dir().join(format!("ferrum_lot_{}", std::process::id()));
    let p = dir.join("model.gguf");
    let p_str = p.to_str().unwrap();
    let corpus = "the cat sat on the mat. ".repeat(20);
    let cfg = TransformerConfig {
        context_len: 4,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        batch_size: 4,
        ..TransformerConfig::default()
    };
    let mut rng = Rng::new(1);
    let (slm1, loaded) =
        GenerativeSLM::load_or_train(p_str, &corpus, &cfg, &mut rng, |_, _| {}).unwrap();
    assert!(!loaded);
    assert!(p.exists());

    let (slm2, loaded) =
        GenerativeSLM::load_or_train(p_str, &corpus, &cfg, &mut rng, |_, _| {}).unwrap();
    assert!(loaded);
    assert_eq!(slm1.to_bytes().unwrap(), slm2.to_bytes().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
