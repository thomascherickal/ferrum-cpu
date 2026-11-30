use super::*;

/// End-to-end int4: a trained transformer serialized to int4 and reloaded
/// must generate deterministically.
#[test]
fn int4_serialize_load_generates() {
    let corpus: String = "the quick brown fox jumps over the lazy dog. ".repeat(8);
    let mut rng = Rng::new(7);
    // dim 32 / 1 block keeps the test cheap while the [32,32] projections are
    // still well above QUANT_MIN_LEN, so int4 packing genuinely engages.
    let slm = GenerativeSLM::train_transformer(&corpus, 8, 32, 4, 1, 64, 1, 0.01, 8, 0, &mut rng)
        .unwrap();

    let bytes = slm.to_bytes_quantized_int4().unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    let loaded = GenerativeSLM::from_bytes(&bytes).unwrap();

    // Generation runs and is deterministic for a fixed RNG.
    let a = loaded
        .generate("the quick", 20, 0.7, &mut Rng::new(99))
        .unwrap();
    let b = loaded
        .generate("the quick", 20, 0.7, &mut Rng::new(99))
        .unwrap();
    assert_eq!(a, b);
    assert!(a.starts_with("the quick"));
    assert_eq!(a.chars().count(), "the quick".chars().count() + 20);
}

#[test]
fn from_vec_loads_like_from_bytes() {
    let slm = tiny_bpe_slm();
    let bytes = slm.to_bytes().unwrap();
    let a = GenerativeSLM::from_bytes(&bytes).unwrap();
    let b = GenerativeSLM::from_vec(bytes).unwrap();
    assert_eq!(a.meta.class_names, b.meta.class_names);
    assert_eq!(a.meta.tokenizer_state, b.meta.tokenizer_state);
    let p = greedy();
    assert_eq!(
        a.generate_tokens("the ", 12, &[], &p, &mut Rng::new(1))
            .unwrap()
            .text,
        b.generate_tokens("the ", 12, &[], &p, &mut Rng::new(1))
            .unwrap()
            .text
    );
    assert!(GenerativeSLM::from_vec(Vec::new()).is_err());
}

#[test]
fn save_f32_roundtrips_exactly_and_creates_parent_dirs() {
    let slm = tiny_bpe_slm();
    let dir = std::env::temp_dir().join(format!("ferrum_save_f32_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested/m.gguf");
    let path = path.to_str().unwrap();
    slm.save_f32(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(crate::loader::gguf_quant(&bytes).unwrap(), "f32");
    let back = GenerativeSLM::load(path).unwrap();
    let p = greedy();
    assert_eq!(
        back.generate_with("the", 20, &p, &mut Rng::new(1)).unwrap(),
        slm.generate_with("the", 20, &p, &mut Rng::new(1)).unwrap()
    );
    // A path whose parent is a regular file cannot be created.
    let blocked = format!("{path}/x.gguf");
    assert!(slm.save_f32(&blocked).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn persist_save_to_unwritable_dir_errors() {
    let slm = tiny_bpe_slm();
    let file = std::env::temp_dir().join(format!("ferrum_persist_blocked_{}", std::process::id()));
    std::fs::write(&file, b"not a directory").unwrap();
    let blocked = format!("{}/x.gguf", file.display());
    assert!(slm.save(&blocked).is_err());
    assert!(slm.save_int4(&blocked).is_err());
    assert!(slm.save_f32(&blocked).is_err());
    let _ = std::fs::remove_file(&file);
}
