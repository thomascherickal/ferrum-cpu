use super::*;

#[test]
fn ggml_type_names_cover_every_exportable_type_and_fall_back() {
    let want = [
        (0, "F32"),
        (1, "F16"),
        (2, "Q4_0"),
        (3, "Q4_1"),
        (6, "Q5_0"),
        (7, "Q5_1"),
        (8, "Q8_0"),
        (9, "Q8_1"),
        (12, "Q4_K"),
        (13, "Q5_K"),
        (14, "Q6_K"),
        (4, "type4"),
        (999, "type999"),
    ];
    for (id, name) in want {
        assert_eq!(ggml_type_name(id), name, "id {id}");
    }
}

#[test]
fn ram_guard_refuses_insufficient_memory() {
    let t = crate::test_util::Tmp::new("export_guard");
    let model = t.write("m.gguf", crate::test_fixtures::tiny_llama_gguf(None, &[]));
    let out = t.path("out.gguf");
    let e = crate::memory::with_available_memory_override(10, || {
        let a = crate::args::Args::parse_for(
            "export-gguf",
            &[model.clone(), out],
            crate::args::spec_for("export-gguf").unwrap(),
        )
        .unwrap();
        cmd_export_gguf(&a).unwrap_err().to_string()
    });
    assert!(e.contains("peak memory"));
}

#[test]
fn distinct_paths_refuses_clobbering_input_or_resume() {
    let t = crate::test_util::Tmp::new("export_distinct");
    let model = t.write("m.gguf", crate::test_fixtures::tiny_llama_gguf(None, &[]));
    let ckpt = t.write("c.flck", b"stub");
    let run = |raw: &[&str]| {
        let a = crate::test_util::args("export-gguf", raw);
        cmd_export_gguf(&a).unwrap_err().to_string()
    };
    let e = run(&[&model, &model]);
    assert!(e.contains("the input") && e.contains("the output"), "{e}");
    let e = run(&[&model, &ckpt, "--resume", &ckpt]);
    assert!(e.contains("the output") && e.contains("--resume"), "{e}");
}
