use super::*;

#[test]
fn do_export_roundtrips_a_tiny_model_with_phases() {
    use ferrum_core::Gguf;
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let src = dir.join(format!("ferrum_gui_export_src_{pid}.gguf"));
    let dst = dir.join(format!("ferrum_gui_export_dst_{pid}.gguf"));
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();

    let p = ExportParams {
        model_path: src.to_string_lossy().into_owned(),
        out_path: dst.to_string_lossy().into_owned(),
        quant: "f32".into(),
        resume: None,
        force: false,
        verbose: false,
    };
    let phases = std::cell::RefCell::new(Vec::<String>::new());
    let r = do_export(&p, &|m| phases.borrow_mut().push(m.to_string()), &|| false).unwrap();

    // Phases arrive in order: opening → loading → encoding (no resume).
    let ph = phases.borrow();
    assert!(ph.len() >= 3, "want ≥3 phases, got {ph:?}");
    assert!(ph[0].starts_with("opening"), "{ph:?}");
    assert!(ph[1].starts_with("loading"), "{ph:?}");
    assert!(ph.last().unwrap().starts_with("encoding"), "{ph:?}");
    assert!(!ph.iter().any(|m| m.starts_with("applying")), "{ph:?}");

    // Result: the reported path/size match the real file, and the summary
    // names F32 tensors (the whole fixture is F32).
    assert_eq!(r.out_path, p.out_path);
    assert_eq!(r.bytes, std::fs::metadata(&p.out_path).unwrap().len());
    assert!(r.bytes > 0);
    assert!(r.tensor_summary.contains("F32"), "{}", r.tensor_summary);

    // The output re-opens and re-loads as a runnable llama model.
    let g = Gguf::open(&p.out_path).unwrap();
    assert_eq!(g.architecture(), Some("llama"));
    g.load_llama_prec(None).unwrap();

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&dst);
}
