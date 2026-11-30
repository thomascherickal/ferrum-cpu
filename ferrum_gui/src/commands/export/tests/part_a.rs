use super::*;

#[test]
fn tensor_types_are_named_as_llama_cpp_names_them() {
    let names: Vec<String> = [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 99]
        .into_iter()
        .map(ggml_type_name)
        .collect();
    assert_eq!(
        names.join(" "),
        "F32 F16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q4_K Q5_K Q6_K type99"
    );
}

#[test]
fn a_cancelled_export_writes_nothing_and_leaves_no_temp_file() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_exportcancel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("src.gguf");
    let dst = dir.join("dst.gguf");
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();
    let p = ExportParams {
        model_path: src.to_string_lossy().into_owned(),
        out_path: dst.to_string_lossy().into_owned(),
        quant: "f32".into(),
        resume: None,
        force: false,
        verbose: false,
    };
    // Cancelled at each of the polls in turn: always an error, never a file.
    for after in 0..2 {
        let polls = std::cell::Cell::new(0);
        let e = do_export(&p, &|_| {}, &|| {
            polls.set(polls.get() + 1);
            polls.get() > after
        })
        .unwrap_err();
        assert!(e.contains("cancelled"), "{e}");
        assert!(!dst.exists(), "no output after a cancel at poll {after}");
        assert!(!dir.join("dst.gguf.tmp").exists());
    }
    // Without a cancel the same call completes.
    assert!(do_export(&p, &|_| {}, &|| false).is_ok());
    assert!(dst.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_output_estimate_matches_cli_heuristic() {
    assert_eq!(export_output_estimate(900, GgufQuant::F32), 900);
    assert_eq!(export_output_estimate(900, GgufQuant::F16), 450);
    assert_eq!(export_output_estimate(900, GgufQuant::Q8_0), 300);
    assert_eq!(export_output_estimate(900, GgufQuant::Q4K), 300);
}

#[test]
fn do_export_rejects_bad_inputs() {
    let base = ExportParams {
        model_path: "/nonexistent.gguf".into(),
        out_path: "/tmp/out.gguf".into(),
        quant: "q8_0".into(),
        resume: None,
        force: false,
        verbose: false,
    };
    let noop = |_: &str| {};
    noop("");

    let mut p = base;
    p.out_path = "  ".into();
    assert!(do_export(&p, &noop, &|| false)
        .unwrap_err()
        .contains("output"));

    p.out_path = "/tmp/out.gguf".into();
    p.quant = "q9_9".into();
    assert!(do_export(&p, &noop, &|| false)
        .unwrap_err()
        .contains("q9_9"));

    // A missing source file is refused by the path check and named.
    p.quant = "q8_0".into();
    assert!(do_export(&p, &noop, &|| false)
        .unwrap_err()
        .contains("does not exist"));

    // Device paths are refused before anything is opened.
    p.out_path = "/dev/null".into();
    assert!(do_export(&p, &noop, &|| false)
        .unwrap_err()
        .contains("not allowed"));
}
