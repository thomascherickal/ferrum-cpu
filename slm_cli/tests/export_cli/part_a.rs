use super::*;

#[test]
fn export_gguf_cli_happy_path() {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let in_path = std::env::temp_dir().join(format!("ferrum_export_cli_in_{pid}_{nanos}.gguf"));
    let out_path = std::env::temp_dir().join(format!("ferrum_export_cli_out_{pid}_{nanos}.gguf"));

    std::fs::write(&in_path, tiny_llama_gguf_bytes()).expect("failed to write input GGUF fixture");

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args([
            "export-gguf",
            in_path.to_str().unwrap(),
            out_path.to_str().unwrap(),
            "--quant",
            "q8_0",
        ])
        .status()
        .expect("failed to spawn train_transformer binary");
    assert!(
        status.success(),
        "export-gguf subcommand exited with failure status: {status:?}"
    );

    assert!(
        out_path.exists(),
        "export-gguf did not produce an output file at {out_path:?}"
    );
    let g = Gguf::open(out_path.to_str().unwrap()).expect("re-opening exported GGUF failed");
    assert_eq!(g.architecture(), Some("llama"));
    g.load_llama_prec(None)
        .expect("exported GGUF failed to load as a runnable model");

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}
