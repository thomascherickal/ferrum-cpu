use super::*;

#[test]
fn re_exports_expose_shared_constants_and_types() {
    assert_eq!(CANCELLED, "export cancelled; nothing was run");
    let prev = Preview {
        modelfile: Some("FROM \"m.gguf\"\n".into()),
        tool: Ok(PathBuf::from("/bin/ollama")),
        commands: vec!["ollama create m".into()],
    };
    assert!(format!("{prev:?}").contains("ollama create m"));
}
