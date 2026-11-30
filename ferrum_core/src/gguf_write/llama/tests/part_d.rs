use super::*;

#[test]
fn write_llama_gguf_surfaces_io_errors_and_leaves_no_temp_file() {
    let src = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = src.load_llama_prec(None).unwrap();
    // The destination is an existing directory, so the final rename fails.
    let dir = std::env::temp_dir().join(format!("ferrum_atomic_dir_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.to_str().unwrap();
    let r = super::super::write_llama_gguf(&model, &src, GgufQuant::F32, p);
    let tmp_left = std::path::Path::new(&format!("{p}.tmp")).exists();
    let _ = std::fs::remove_dir(&dir);
    assert!(r.is_err());
    assert!(!tmp_left);
    // An unwritable directory fails at the first write.
    assert!(super::super::write_llama_gguf(
        &model,
        &src,
        GgufQuant::F32,
        "/nonexistent-dir/x.gguf"
    )
    .is_err());
}

#[test]
fn model_write_gguf_is_the_atomic_file_form_of_llama_gguf_bytes() {
    let src = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = src.load_llama_prec(None).unwrap();
    let path = std::env::temp_dir().join(format!("ferrum_model_write_{}.gguf", std::process::id()));
    model
        .write_gguf(&src, GgufQuant::F32, path.to_str().unwrap())
        .unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        on_disk,
        llama_gguf_bytes(&model, &src, GgufQuant::F32).unwrap()
    );
}
