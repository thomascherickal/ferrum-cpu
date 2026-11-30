use super::*;

#[test]
fn default_config_is_valid() {
    let d = TransformerConfig::default();
    assert_eq!(d.embed_dim % d.num_heads, 0);
    assert!(d.context_len > 0 && d.num_blocks > 0 && d.epochs > 0);
}

#[test]
fn train_transformer_config_trains_a_generating_model() {
    let mut rng = Rng::new(1);
    let mut epochs_seen = 0usize;
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &tiny_config(), &mut rng, |_, _| {
        epochs_seen += 1;
    })
    .unwrap();
    assert_eq!(epochs_seen, tiny_config().epochs);
    assert_eq!(slm.meta.task, TaskType::TransformerSLM);
    let out = slm
        .generate("the quick brown fox", 20, 0.8, &mut Rng::new(2))
        .unwrap();
    assert!(out.chars().count() >= "the quick brown fox".chars().count() + 20);
}

#[test]
fn save_writes_int8_gguf_and_load_roundtrips() {
    let path = temp_model_path("save_load");
    let mut rng = Rng::new(3);
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &tiny_config(), &mut rng, |_, _| {})
        .unwrap();
    slm.save(path.to_str().unwrap()).unwrap();

    // Saved file must be int8 GGUF.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(ferrum_core::loader::gguf_quant(&bytes).unwrap(), "int8");

    // Loading restores a working model with the same metadata, and generation
    // from the loaded model is deterministic given the same RNG seed.
    let loaded = GenerativeSLM::load(path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.meta.task, TaskType::TransformerSLM);
    assert_eq!(loaded.meta.class_names, slm.meta.class_names);
    assert_eq!(loaded.meta.input_dim, slm.meta.input_dim);
    let a = loaded
        .generate("the quick", 15, 0.8, &mut Rng::new(9))
        .unwrap();
    let b = loaded
        .generate("the quick", 15, 0.8, &mut Rng::new(9))
        .unwrap();
    assert_eq!(a, b);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn save_creates_parent_directories() {
    let mut dir = std::env::temp_dir();
    dir.push(format!("ferrum_test_nested_{}", std::process::id()));
    let path = dir.join("deep").join("model.gguf");
    let mut rng = Rng::new(4);
    let slm = GenerativeSLM::train_transformer_config(CORPUS, &tiny_config(), &mut rng, |_, _| {})
        .unwrap();
    slm.save(path.to_str().unwrap()).unwrap();
    assert!(path.exists());
    let _ = std::fs::remove_dir_all(&dir);
}
